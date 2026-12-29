"""Numerical tests for a private CPU wrapper. No timings and no installation."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


class DecodeKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(SCRIPTS))
        cls.addClassCleanup(sys.path.remove, str(SCRIPTS))
        try:
            import torch
            from switch_gdn_kernels import conv
        except ImportError as exc:
            raise unittest.SkipTest("requires local torch") from exc
        if torch.__version__ != "2.8.0+cpu" or not torch.backends.mkldnn.enabled:
            raise unittest.SkipTest("requires pinned CPU runtime")
        cls.torch, cls.kernel = torch, conv

    def setUp(self):
        torch = self.torch
        g = torch.Generator(device="cpu").manual_seed(7)
        self.state = torch.randn((1, 4, 544), generator=g, device="cpu").transpose(1, 2)
        self.x = torch.randn((1, 544, 1), generator=g, device="cpu")
        self.w = torch.randn((544, 4), generator=g, device="cpu")
        self.events = []

    def exact(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.detach().numpy().tobytes(), expected.detach().numpy().tobytes())

    def test_rounding_counterexample_and_exact_last_window(self):
        torch = self.torch
        f = torch.nn.functional
        with torch.inference_mode():
            joined = torch.cat((self.state, self.x), dim=-1)
            raw = f.conv1d(joined, self.w.unsqueeze(1), groups=544)
            expected = f.silu(raw[..., -1:])
            window = joined[..., 1:].contiguous()
            one = f.conv1d(window, self.w.unsqueeze(1), groups=544)
            self.exact(one, raw[..., -1:])
            # A different accumulation order is not a byte-compatible solution.
            wrong = f.silu((window * self.w).sum(-1, keepdim=True))
            self.assertFalse(torch.equal(wrong, expected))
            # The contiguous SiLU can round differently depending on CPU ISA.
            # Check its dispatch input layout even on hosts where the values tie.
            used = []

            def observed(z):
                used.append(z.stride())
                return f.silu(z)

            class Observe:
                silu = staticmethod(observed)

                @staticmethod
                def conv1d(data, *args, **kwargs):
                    self.exact(data, window)
                    return f.conv1d(data, *args, **kwargs)

            addr = self.state.data_ptr()
            weight = self.w.clone()
            x = self.x.clone()
            with patch.object(self.kernel, "F", Observe):
                update = self.kernel.make(self.fail, self.events.append)
                out = update(
                    hidden_states=self.x, conv_state=self.state, weight=self.w, activation="silu"
                )
            self.exact(out, expected)
            self.assertEqual(used, [(1088, 2, 1)])
            self.assertEqual(self.events, ["hit"])
            self.assertEqual(self.state.data_ptr(), addr)
            self.exact(self.state, window)
            self.exact(self.x, x)
            self.exact(self.w, weight)
            self.assertEqual(out.stride(), expected.stride())
            self.assertNotEqual(out.data_ptr(), self.state.data_ptr())

    def test_dense_views_with_larger_backing_store_and_read_only_parameter(self):
        torch = self.torch
        with torch.no_grad():
            storage = torch.ones((1, 127, 544), device="cpu")
            state = storage[:, -4:].transpose(1, 2)
            state.copy_(self.state)
            weight = torch.nn.Parameter(self.w.unsqueeze(1)).squeeze(1)
            self.assertTrue(weight.requires_grad)
            run = self.kernel.make(self.fail, self.events.append)
            for x in (self.x, -self.x, self.x * 2):
                full = torch.cat((state, x), dim=-1)
                two = torch.nn.functional.conv1d(full, weight.unsqueeze(1), groups=544)
                self.exact(run(x, state, weight), torch.nn.functional.silu(two[..., -1:]))
                self.exact(state, full[..., 1:])
            self.assertTrue((storage[:, :-4] == 1).all().item())
            self.assertEqual(self.events, ["hit"] * 3)

    def test_ineligible_calls_fall_back_once_before_mutation(self):
        torch = self.torch
        x, s, w = self.x, self.state, self.w
        before = s.clone()
        sentinel = object()
        seen = []

        def original(*args):
            seen.append(args)
            self.exact(s, before)
            return sentinel

        run = self.kernel.make(original, self.events.append)

        def fallback(a=x, b=s, c=w, bias=None, activation=None):
            self.events.clear()
            seen.clear()
            self.assertIs(run(a, b, c, bias, activation), sentinel)
            self.assertEqual(self.events, ["fallback"])
            self.assertEqual(len(seen), 1)
            for received, expected in zip(seen[0], (a, b, c, bias, activation)):
                self.assertIs(received, expected)

        with torch.enable_grad():
            fallback()
        with torch.no_grad():
            with torch.autocast("cpu"):
                fallback()
            fallback(a=x.clone().requires_grad_())
            fallback(b=s.clone().requires_grad_())
            fallback(a=x.bfloat16())
            fallback(a=x.expand(1, 544, 2))
            fallback(a=x.fill_(float("nan")))
            x.zero_()
            fallback(c=w.t())
            fallback(b=s[:, :1].expand(1, 544, 4))
            fallback(b=s.reshape(1, 544, 4)[:, :, :3])
            fallback(a=s[..., :1])
            fallback(c=s.transpose(1, 2).reshape(544, 4))
            fallback(bias=w[:, 0])
            fallback(activation="relu")

    def test_partial_alias_from_separate_storage_wrappers(self):
        torch = self.torch
        with torch.no_grad():
            array = self.state.transpose(1, 2).numpy().reshape(-1)
            x = torch.from_numpy(array[3:547]).reshape(1, 544, 1)
            self.assertNotEqual(
                x.untyped_storage().data_ptr(), self.state.untyped_storage().data_ptr()
            )
            run = self.kernel.make(lambda *args: args[0], self.events.append)
            self.assertIs(run(x, self.state, self.w), x)
            self.assertEqual(self.events, ["fallback"])

    @unittest.skipUnless(
        os.environ.get("MST_CONV_PROBE") and os.environ.get("MST_CONV_FEEDBACK"),
        "requires private audited tiny CPU fixture and feedback",
    )
    def test_private_replay_and_full_layer_states(self):
        import switch_conv_history as history
        from switch_state_capture import _cached, _round, weights
        from switch_gdn_lengths import _prompt

        root = Path(os.environ["MST_CONV_PROBE"]).resolve()
        feedback = Path(os.environ["MST_CONV_FEEDBACK"]).resolve()
        folder = feedback / "followup" / "convolution"
        torch = self.torch
        with patch.dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            USE_TF="0",
            USE_FLAX="0",
        ):
            history.run(
                root, study=os.environ.get("MST_CONV_STUDY"), feedback=feedback, replay=folder
            )
            protocol, spec, gold = history.hybrid._source(root)
            model = history.hybrid._model(root, protocol)
        owners = [model.model.layers[i].linear_attn for i in history.LAYERS]
        original = [obj.causal_conv1d_update for obj in owners]
        tested = [self.kernel.make(fn, self.events.append) for fn in original]
        raw = history._load(folder, "raw.json")
        with torch.inference_mode():
            for row in raw["events"]:
                arrays = {
                    k: torch.from_numpy(history._array(row[k], n).copy())
                    for k, n in history.FIELDS.items()
                }
                index = history.LAYERS.index(row["layer"])
                state = arrays["before"].transpose(1, 2).contiguous().transpose(1, 2)
                out = tested[index](
                    arrays["input"], state, owners[index].conv1d.weight.squeeze(1), None, "silu"
                )
                self.exact(out, arrays["activation"])
                self.exact(state, arrays["after"])
                last = torch.nn.functional.conv1d(
                    arrays["after"], owners[index].conv1d.weight, groups=544
                )
                self.exact(last, arrays["convolution"][..., -1:])
                # The contiguous variant can pass a tolerance test but miss
                # a bitwise check. The exact test above uses the real output.
                torch.testing.assert_close(
                    torch.nn.functional.silu(last), out, rtol=1e-5, atol=1e-6
                )
            self.assertEqual(self.events, ["hit"] * 6)
            for n in (5, 63, 64, 65, 127):
                self.events.clear()
                local = dict(spec, prompt_tokens=n, decode_steps=3 if n == 5 else 1)

                def capture():
                    return _round(
                        model, list(model.model.layers), _prompt(n), local, history._paths, _cached
                    )["steps"]

                left = capture()
                if n == 5:
                    self.assertEqual(left, gold)
                try:
                    for owner, fn in zip(owners, tested):
                        owner.causal_conv1d_update = fn
                    self.assertEqual(capture(), left)
                finally:
                    for owner, fn in zip(owners, original):
                        owner.causal_conv1d_update = fn
                self.assertEqual(capture(), left)
                self.assertEqual(self.events, ["hit"] * (2 * local["decode_steps"]))
                self.assertEqual(weights(model), spec["weights_sha256"])
