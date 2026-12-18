import unittest
from ipaddress import IPv4Interface
from unittest.mock import patch

from starlette.responses import PlainTextResponse
from starlette.testclient import TestClient

from experiments.lan import LocalOnly, lan_interface


class LanTests(unittest.TestCase):
    def request(self, peer, dest="10.1.2.3", **headers):
        guard = LocalOnly(PlainTextResponse("ok"), IPv4Interface("10.1.2.3/16"))
        with_client = TestClient(guard, base_url="http://" + dest, client=(peer, 12345))
        return with_client.get("/", headers=headers).status_code

    def test_allowed(self):
        self.assertEqual(self.request("10.1.3.4"), 200)
        self.assertEqual(self.request("127.0.0.1", "127.0.0.1"), 200)

    def test_rejected(self):
        self.assertEqual(
            self.request("10.2.2.3", **{"X-Forwarded-For": "10.1.1.3"}), 403
        )
        self.assertEqual(self.request("10.1.2.5", "127.0.0.1"), 403)
        self.assertEqual(self.request("10.1.2.5", host="bad.invalid"), 400)

    @patch("experiments.lan.ip_json")
    @patch("experiments.lan.Path.exists", return_value=True)
    def test_no_public_address(self, exists, ip_json):
        ip_json.side_effect = [
            [{"dev": "eth0"}],
            [{"addr_info": [{"local": "203.0.113.1", "prefixlen": 24}]}],
        ]
        with self.assertRaises(SystemExit):
            lan_interface()

    @patch("experiments.lan.ip_json")
    @patch("experiments.lan.Path.exists", side_effect=[False, True])
    def test_skips_vpn(self, exists, ip_json):
        ip_json.side_effect = [
            [{"dev": "tun0"}, {"dev": "wifi"}],
            [{"addr_info": [{"local": "192.168.10.1", "prefixlen": 24}]}],
        ]
        self.assertEqual(str(lan_interface()), "192.168.10.1/24")
        ip_json.assert_called_with("address", "show", "dev", "wifi")
