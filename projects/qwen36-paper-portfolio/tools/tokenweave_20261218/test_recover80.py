import unittest
from recover80 import parse,PREFIX


class Receipt(unittest.TestCase):
    def setUp(self):
        self.prefix="".join("INFO 12-23 00:07:31 "+k+"\n" for k in PREFIX).encode()
        self.body=b'{"rank": 0}\n'

    def test_exact(self):
        self.assertEqual(parse(self.prefix+self.body),{"rank":0})

    def test_refusal(self):
        for blob in (self.body,self.prefix.replace(b"ascend",b"fake")+self.body,
                     self.prefix+self.body*2,self.prefix+b'{"rank": 3, "rank": 0}\n',
                     self.prefix+self.body[:-1],self.prefix+b'{"rank": NaN}\n'):
            with self.assertRaises(ValueError):
                parse(blob)
