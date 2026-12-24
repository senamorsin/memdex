"""No network, user manager or persistent result files are used in these checks."""

import io
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import call, patch

import httpx

from experiments import uptime


class Uptime(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = root / "stats" / "checks.sqlite3"
        self.enterContext(patch.object(uptime, "DATABASE", self.path))
        self.enterContext(patch.dict("os.environ", XDG_RUNTIME_DIR=str(root)))
        self.commands = self.enterContext(patch("subprocess.check_output"))
        self.commands.return_value = str(Path.cwd()) + "\n"
        self.transport = self.enterContext(patch("httpx.HTTPTransport"))

    def probes(self, *answers):
        replies = iter(answers)
        requests = []

        def respond(request):
            requests.append(request)
            answer = next(replies)
            if isinstance(answer, Exception):
                raise answer
            if isinstance(answer, httpx.Response):
                return answer
            return httpx.Response(200, json=answer, headers={"set-cookie": "x=private"})

        self.transport.return_value = httpx.MockTransport(respond)
        return requests

    def test_only_guest_gets_and_configured_sockets_with_no_cookie_replay(self):
        requests = self.probes(
            {"available": True},
            {"status": "ok"},
            {"status": "loading"},
            {"size": 768, "available": True, "busy": True},
            {"size": 512, "available": True},
        )
        self.assertEqual(uptime.sample(), (True, True, False, True, False, True))
        self.assertGreater(
            requests[0].extensions["timeout"]["read"],
            requests[-1].extensions["timeout"]["read"],
        )
        self.assertEqual(
            [str(r.url) for r in requests],
            [
                "http://127.0.0.1:8731/api/generation",
                "http://127.0.0.1:11471/health",
                "http://127.0.0.1:11472/health",
                "http://127.0.0.1/health",
                "http://127.0.0.1/health",
            ],
        )
        for req in requests:
            self.assertEqual(req.method, "GET")
            self.assertEqual(req.content, b"")
            self.assertFalse(
                {"authorization", "cookie", "x-memdex-user"} & req.headers.keys()
            )
            self.assertTrue(
                all(0 < t <= 10 for t in req.extensions["timeout"].values())
            )
        runtime = self.path.parent.parent
        self.assertEqual(
            self.transport.call_args_list,
            [
                call(uds=None, trust_env=False),
                call(uds=None, trust_env=False),
                call(uds=None, trust_env=False),
                call(
                    uds=str(runtime / "memdex-flux-tunnel/flux.sock"), trust_env=False
                ),
                call(
                    uds=str(runtime / "memdex-flux-fallback-tunnel/flux.sock"),
                    trust_env=False,
                ),
            ],
        )

    def test_unavailable_invalid_and_redirect_responses_do_not_count_as_ready(self):
        requests = self.probes(
            {"available": False},
            httpx.Response(302, headers={"location": "https://invalid.example"}),
            httpx.Response(200, content=b"broken"),
            httpx.ReadTimeout("timeout"),
            httpx.Response(503, json={"size": 768, "available": True}),
        )
        self.assertEqual(uptime.sample(), (True, False, False, False, False, False))
        self.assertEqual(len(requests), 5)

    def test_disabled_and_foreign_units_are_not_probed_or_counted_as_failures(self):
        self.commands.side_effect = [
            subprocess.CalledProcessError(1, "systemctl"),
            "",
            "/another/checkout",
        ]
        requests = self.probes({"available": 1}, [], {"status": "ok"})
        self.assertEqual(uptime.sample(), (False, False, True, None, None, False))
        self.assertEqual(len(requests), 3)
        self.assertEqual(
            [x.args[0][2] for x in self.commands.call_args_list],
            ["is-enabled", "is-enabled", "show"],
        )

    def rows(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT * FROM samples ORDER BY stamp").fetchall()

    def report(self, when):
        output = io.StringIO()
        with redirect_stdout(output):
            uptime.report(self.path, when)
        return output.getvalue()

    def test_empty_report_creates_nothing_and_old_samples_expire(self):
        self.assertIn("проверок нет", self.report(0))
        self.assertFalse(self.path.parent.exists())
        uptime.record(self.path, 0, (True,) * 6)
        self.assertIn("проверок нет", self.report(uptime.RETENTION))
        uptime.record(self.path, uptime.RETENTION, (False,) * 6)
        self.assertEqual(self.rows(), [(uptime.RETENTION, 0, 0, 0, 0, 0, 0)])

    def test_duplicate_minutes_gaps_and_unmeasured_components_do_not_inflate_rates(
        self,
    ):
        uptime.record(self.path, 1, (False,) * 6)
        uptime.record(self.path, 40, (True, False, True, None, None, True))
        uptime.record(self.path, 60, (True, False, False, False, None, True))
        uptime.record(self.path, 180, (False, True, True, True, None, False))
        report = self.report(360)
        self.assertIn("Проверок 3 · минут с замерами 3 · пропусков 2 (3 мин)", report)
        self.assertIn("FLUX  50.00% (1/2)", report)
        self.assertIn("FLUX резерв  нет данных", report)
        self.assertIn("Генерация  66.67% (2/3)", report)
        self.assertIn("Генерация с LLM  33.33% (1/3)", report)

    def test_watch_deducts_probe_duration_from_the_interval(self):
        with (
            patch("sys.argv", ["uptime", "--watch"]),
            patch.object(uptime, "sample", return_value=(True,) * 6),
            patch.object(uptime, "time") as clock,
        ):
            clock.monotonic.side_effect = [0, 7, 60, 65]
            clock.time.side_effect = [0, 60]
            clock.sleep.side_effect = [None, KeyboardInterrupt]
            with self.assertRaises(KeyboardInterrupt):
                uptime.main()
            self.assertEqual(clock.sleep.call_args_list, [call(53), call(55)])
        self.assertEqual([row[0] for row in self.rows()], [0, 60])
