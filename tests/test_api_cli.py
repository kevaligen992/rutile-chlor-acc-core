"""Integration tests for the HTTP API server routes and CLI subcommands."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rutile_chlor_acc.cli import main as cli_main
from rutile_chlor_acc.conv_bench.service import generate_synthetic_charges
from rutile_chlor_acc.http_api import create_http_server


def _sample_payload_charges(count: int = 8, start_seq: int = 1) -> list[dict[str, object]]:
    items = generate_synthetic_charges(count=count, seed=1408 + start_seq, include_edge_cases=True)
    out = []
    for idx, item in enumerate(items):
        out.append(
            {
                "furnace_id": item.furnace_id,
                "campaign_id": item.campaign_id,
                "cycle_ts_ms": item.cycle_ts_ms + start_seq * 1000,
                "charge_seq": start_seq + idx,
                "ore_kg": item.ore_kg,
                "coke_kg": item.coke_kg,
                "cl2_gauge_kpa": item.cl2_gauge_kpa,
                "bed_temp_c": item.bed_temp_c,
                "o2_cl2_ratio": item.o2_cl2_ratio,
                "tio2_grade_pct": item.tio2_grade_pct,
                "chlorine_vel_mps": item.chlorine_vel_mps,
                "sparger_dp_kpa": item.sparger_dp_kpa,
                "ticl4_conversion": item.ticl4_conversion,
                "recipe_version": item.recipe_version,
                "is_padded": item.is_padded,
                "prev_bed_temp_c": item.prev_bed_temp_c,
            }
        )
    return out


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmpdir.name) / "api_test.sqlite3")
        self.server = create_http_server(host="127.0.0.1", port=0, db_path=self.db_path)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2.0)
        self._tmpdir.cleanup()

    def _request_json(
        self,
        method: str,
        path: str,
        body: dict[str, object] | None = None,
    ) -> tuple[int, dict[str, object]]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_endpoints(self) -> None:
        code_h, health = self._request_json("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["journal_mode"], "wal")

        code_r, routes = self._request_json("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/chlorinator/charges/align", paths)
        self.assertIn("/chlorinator/checkpoints", paths)
        self.assertIn("/chlorinator/shards/retract", paths)
        self.assertIn("/chlorinator/rules", paths)

    def test_align_idempotency_and_optimistic_lock_conflict_over_http(self) -> None:
        payload = {
            "idempotency_key": "http-idem-01",
            "shard_id": "http-shard-01",
            "expected_revision": 0,
            "slice_size": 3,
            "verify_parity": True,
            "charges": _sample_payload_charges(10, start_seq=1),
        }
        code1, res1 = self._request_json("POST", "/chlorinator/charges/align", payload)
        self.assertEqual(code1, 200)
        self.assertFalse(res1["idempotent_replay"])
        self.assertTrue(res1["five_mode_parity"]["parity_passed"])

        code2, res2 = self._request_json("POST", "/chlorinator/charges/align", payload)
        self.assertEqual(code2, 200)
        self.assertTrue(res2["idempotent_replay"])
        self.assertEqual(res1["checkpoint"]["checkpoint_id"], res2["checkpoint"]["checkpoint_id"])

        stale_payload = dict(payload)
        stale_payload["idempotency_key"] = "http-idem-stale"
        stale_payload["shard_id"] = "http-shard-stale"
        stale_payload["expected_revision"] = 0
        code_err, err_body = self._request_json("POST", "/chlorinator/charges/align", stale_payload)
        self.assertEqual(code_err, 409)
        self.assertEqual(err_body["actual_revision"], 1)

    def test_checkpoints_listing_and_shard_retraction_over_http(self) -> None:
        p1 = {
            "idempotency_key": "k-s1",
            "shard_id": "shard-http-1",
            "charges": _sample_payload_charges(6, start_seq=1),
        }
        p2 = {
            "idempotency_key": "k-s2",
            "shard_id": "shard-http-2",
            "charges": _sample_payload_charges(6, start_seq=20),
        }
        self.assertEqual(self._request_json("POST", "/chlorinator/charges/align", p1)[0], 200)
        self.assertEqual(self._request_json("POST", "/chlorinator/charges/align", p2)[0], 200)

        code_ret, ret_body = self._request_json(
            "POST", "/chlorinator/shards/retract", {"shard_id": "shard-http-1"}
        )
        self.assertEqual(code_ret, 200)
        self.assertEqual(ret_body["replayed_shards"], ["shard-http-2"])
        self.assertEqual(ret_body["checkpoint"]["revision"], 3)

        code_list, list_body = self._request_json("GET", "/chlorinator/checkpoints?limit=10")
        self.assertEqual(code_list, 200)
        self.assertEqual(list_body["count"], 3)

    def test_rules_update_endpoint_persists_new_safety_threshold(self) -> None:
        code, body = self._request_json(
            "POST",
            "/chlorinator/rules",
            {"max_sparger_dp_kpa": 46.5, "rule_revision": "rule-hot-2"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["safety_rule"]["rule_revision"], "rule-hot-2")
        self.assertAlmostEqual(body["safety_rule"]["max_sparger_dp_kpa"], 46.5)

    def test_corrected_payload_under_same_idempotency_key_returns_conflict(self) -> None:
        payload = {
            "idempotency_key": "idem-rebind",
            "shard_id": "rebind-shard",
            "charges": _sample_payload_charges(6, start_seq=1),
        }
        code_first, _ = self._request_json("POST", "/chlorinator/charges/align", payload)
        self.assertEqual(code_first, 200)

        changed = json.loads(json.dumps(payload))
        changed["charges"][0]["bed_temp_c"] = 900.0
        code_err, err_body = self._request_json("POST", "/chlorinator/charges/align", changed)
        self.assertEqual(code_err, 409)
        self.assertEqual(err_body["error_type"], "idempotency_conflict")
        self.assertEqual(err_body["bound_shard_id"], "rebind-shard")

    def test_shard_ledger_and_reconcile_routes_expose_frozen_and_current_verdicts(self) -> None:
        align = {
            "idempotency_key": "ledger-k",
            "shard_id": "ledger-shard",
            "charges": _sample_payload_charges(10, start_seq=1),
        }
        self.assertEqual(self._request_json("POST", "/chlorinator/charges/align", align)[0], 200)

        code_ledger, ledger = self._request_json("GET", "/chlorinator/shards?shard_id=ledger-shard")
        self.assertEqual(code_ledger, 200)
        self.assertEqual(ledger["rule_revision"], "rule-v1")
        self.assertTrue(ledger["frozen_decisions"])

        code_list, listing = self._request_json("GET", "/chlorinator/shards")
        self.assertEqual(code_list, 200)
        self.assertGreaterEqual(listing["count"], 1)

        code_missing, missing = self._request_json("GET", "/chlorinator/shards?shard_id=nope")
        self.assertEqual(code_missing, 404)
        self.assertIn("error", missing)

        self._request_json(
            "POST", "/chlorinator/rules",
            {"max_sparger_dp_kpa": 22.0, "rule_revision": "rule-hot-3"},
        )
        code_rec, report = self._request_json(
            "POST", "/chlorinator/reconcile", {"shard_ids": ["ledger-shard"]}
        )
        self.assertEqual(code_rec, 200)
        self.assertEqual(report["current_rule_revision"], "rule-hot-3")
        self.assertEqual(report["scope_shard_ids"], ["ledger-shard"])
        self.assertGreaterEqual(report["newly_caught"], 1)

    def test_cli_demo_and_fault_replay_return_zero_and_valid_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo", "--charges", "24", "--slice-size", "5"])
        self.assertEqual(rc_demo, 0)
        parsed_demo = json.loads(buf_demo.getvalue())
        self.assertTrue(parsed_demo["five_mode_parity"]["parity_passed"])

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            rc_fault = cli_main(["fault-replay"])
        self.assertEqual(rc_fault, 0)
        parsed_fault = json.loads(buf_fault.getvalue())
        self.assertTrue(parsed_fault["all_passed"])

    def test_cli_bench_outputs_throughput_p95_and_peak_kb(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--charges", "100", "--slice-size", "10"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["charges_processed"], 100)
        self.assertIn("throughput_charges_per_sec", data)
        self.assertIn("p95_ms", data)
        self.assertIn("peak_kb", data)
        self.assertTrue(data["parity_passed"])


if __name__ == "__main__":
    unittest.main()
