import time
import unittest

import line_sim
import main


class LineSimulationTests(unittest.TestCase):
    def setUp(self):
        self.state = line_sim.new_state(now=1000.0)

    def run_for(self, seconds, start=1000.0):
        self.state = line_sim.apply_command(self.state, "START", start)
        return start + seconds

    def test_forced_failure_gets_a_defect_class(self):
        self.state = line_sim.apply_command(self.state, "SIMULATE_FAIL", 1000.0)  # before start: first unit
        now = self.run_for(3.8)
        snap = line_sim.snapshot(self.state, now)
        self.assertEqual(snap["total_units"], 1)
        self.assertEqual(snap["nok_units"], 1)
        self.assertEqual(snap["recent_logs"][0]["status"], "FAIL")
        self.assertIn(snap["recent_logs"][0]["defect"], line_sim.DEFECT_CLASSES)

    def test_simulate_fail_while_running_targets_the_next_unit(self):
        now = self.run_for(1.0)
        self.state = line_sim.apply_command(self.state, "SIMULATE_FAIL", now)
        self.assertIn(1, self.state["forced"])
        self.assertEqual(line_sim.unit(self.state, 1)[0], "FAIL")

    def test_counts_are_a_pure_function_of_time(self):
        now = self.run_for(3 * line_sim.CYCLE_SECONDS + 0.5)
        a, b = line_sim.snapshot(self.state, now), line_sim.snapshot(dict(self.state), now)
        self.assertEqual(a, b)
        self.assertEqual(a["total_units"], 3)
        self.assertEqual(a["status_cycle"], 3)
        self.assertEqual(a["ok_units"] + a["nok_units"], 3)

    def test_pause_and_estop_freeze_the_clock(self):
        now = self.run_for(5.0)
        self.state = line_sim.apply_command(self.state, "PAUSE", now)
        self.assertEqual(line_sim.sim_time(self.state, now + 60), 5.0)
        self.state = line_sim.apply_command(self.state, "START", now + 60)
        self.state = line_sim.apply_command(self.state, "ESTOP", now + 62)
        self.assertEqual(line_sim.sim_time(self.state, now + 999), 7.0)
        self.assertEqual(line_sim.snapshot(self.state, now + 999)["system_mode"], "ESTOP")

    def test_simulated_estop_requires_reset_before_restart(self):
        state = line_sim.apply_command(self.state, "START", 1000.0)
        stopped = line_sim.apply_command(state, "ESTOP", 1005.0)
        self.assertEqual(stopped["mode"], "ESTOP")
        self.assertEqual(line_sim.apply_command(stopped, "START", 1010.0), stopped)
        self.assertEqual(line_sim.snapshot(stopped, 1020.0)["system_mode"], "ESTOP")
        reset = line_sim.apply_command(stopped, "RESET", 1020.0)
        self.assertEqual(reset["mode"], "PAUSED")
        started = line_sim.apply_command(reset, "START", 1021.0)
        self.assertEqual(started["mode"], "RUNNING")

    def test_reset_starts_a_fresh_line(self):
        now = self.run_for(9.0)
        self.state = line_sim.apply_command(self.state, "RESET", now)
        snap = line_sim.snapshot(self.state, now + 5)
        self.assertEqual((snap["system_mode"], snap["total_units"], snap["current_unit_status"]), ("PAUSED", 0, "PENDING"))

    def test_history_matches_snapshot(self):
        now = self.run_for(10 * line_sim.CYCLE_SECONDS)
        rows = line_sim.history(self.state, now)
        snap = line_sim.snapshot(self.state, now)
        self.assertEqual(len(rows), snap["total_units"])
        self.assertEqual(sum(r["status"] == "OK" for r in rows), snap["ok_units"])


class OkCountTests(unittest.TestCase):
    """snapshot/history must stay exact while no longer hashing every unit ever produced."""

    def brute_force_ok(self, state, n):
        return sum(line_sim.unit(state, c)[0] == "OK" for c in range(n))

    def test_ok_before_matches_brute_force_around_block_edges(self):
        state = line_sim.apply_command(line_sim.new_state(1000.0), "SIMULATE_FAIL", 1000.0)
        state["forced"] = [0, 5, line_sim.BLOCK - 1, line_sim.BLOCK, 3 * line_sim.BLOCK + 7]
        b = line_sim.BLOCK
        for n in (0, 1, b - 1, b, b + 1, 2 * b, 3 * b + 7, 3 * b + 8, 4 * b + 100):
            self.assertEqual(line_sim.ok_before(state, n), self.brute_force_ok(state, n), n)

    def test_forced_cycles_change_the_count(self):
        state = line_sim.new_state(1000.0)
        base = line_sim.ok_before(state, 200)
        state["forced"] = [c for c in range(200) if line_sim.unit(state, c)[0] == "OK"][:3]
        self.assertEqual(line_sim.ok_before(state, 200), base - 3)

    def test_history_with_limit_equals_tail_of_full_history(self):
        now = 10_000_000.0
        state = line_sim.apply_command(line_sim.new_state(now - 86400), "START", now - 86400)
        full = line_sim.history(state, now)
        self.assertEqual(line_sim.history(state, now, 20), full[-20:])

    def test_week_old_running_line_is_fast_once_warm(self):
        now = 10_000_000.0
        state = line_sim.apply_command(line_sim.new_state(now - 7 * 86400), "START", now - 7 * 86400)
        snap = line_sim.snapshot(state, now)  # warms the block cache
        done = snap["total_units"]
        self.assertGreater(done, 100_000)
        self.assertEqual(snap["ok_units"], self.brute_force_ok(state, done))
        start = time.perf_counter()
        line_sim.snapshot(state, now)
        self.assertLess(time.perf_counter() - start, 0.1)  # was ~0.33 s on every poll before caching


class DashboardRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = main.app.test_client()

    def test_api_data_exposes_twin_sync_fields(self):
        payload = self.client.get("/api/data").get_json()
        for key in ("sim_time", "cycle_seconds", "current_unit_id", "status_cycle", "current_defect", "system_mode"):
            self.assertIn(key, payload)
        self.assertEqual(payload["cycle_seconds"], main.ANIMATION_CYCLE)

    def test_visitors_have_independent_lines(self):
        alice, bob = main.app.test_client(), main.app.test_client()
        alice.post("/api/control", json={"command": "START"})
        bob.post("/api/control", json={"command": "ESTOP"})
        self.assertEqual(alice.get("/api/data").get_json()["system_mode"], "RUNNING")
        self.assertEqual(bob.get("/api/data").get_json()["system_mode"], "ESTOP")

    def test_state_survives_without_server_memory(self):
        # The line lives in the signed cookie: a fresh app instance with the same cookie sees the same line.
        self.client.post("/api/control", json={"command": "START"})
        cookie = self.client.get_cookie("session")
        other = main.app.test_client()
        other.set_cookie("session", cookie.value)
        self.assertEqual(other.get("/api/data").get_json()["system_mode"], "RUNNING")

    def test_polls_do_not_rewrite_the_session_cookie(self):
        self.client.get("/api/data")  # creates the line
        self.assertNotIn("Set-Cookie", self.client.get("/api/data").headers)

    def test_security_headers(self):
        headers = self.client.get("/").headers
        for header in main.SECURITY_HEADERS:
            self.assertIn(header, headers)

    def test_control_without_json_body_is_ignored(self):
        response = self.client.post("/api/control", data="x")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ignored")
        self.assertFalse(response.get_json()["applied"])

    def test_control_rejects_unexpected_json_shapes_without_crashing(self):
        for payload in ([], ["START"], {"command": []}, {"command": {}}, {"command": 42}):
            response = self.client.post("/api/control", json=payload)
            self.assertEqual(response.status_code, 200, payload)
            self.assertEqual(response.get_json()["status"], "ignored", payload)
            self.assertFalse(response.get_json()["applied"], payload)

    def test_hmi_estop_latch_is_reflected_in_command_response(self):
        self.client.post("/api/control", json={"command": "START"})
        stop = self.client.post("/api/control", json={"command": "ESTOP"}).get_json()
        self.assertTrue(stop["applied"])
        self.assertEqual(stop["mode"], "ESTOP")
        blocked = self.client.post("/api/control", json={"command": "START"}).get_json()
        self.assertFalse(blocked["applied"])
        self.assertEqual(blocked["status"], "ignored")
        self.assertEqual(blocked["mode"], "ESTOP")
        reset = self.client.post("/api/control", json={"command": "RESET"}).get_json()
        self.assertTrue(reset["applied"])
        self.assertEqual(reset["mode"], "PAUSED")
        restarted = self.client.post("/api/control", json={"command": "START"}).get_json()
        self.assertTrue(restarted["applied"])
        self.assertEqual(restarted["mode"], "RUNNING")

    def test_hmi_command_acknowledgements_match_applied_state(self):
        start = self.client.post("/api/control", json={"command": "START"}).get_json()
        self.assertEqual(start["status"], "ok")
        self.assertTrue(start["applied"])
        self.assertEqual(start["mode"], "RUNNING")

        repeated = self.client.post("/api/control", json={"command": "START"}).get_json()
        self.assertEqual(repeated["status"], "ignored")
        self.assertFalse(repeated["applied"])
        self.assertEqual(repeated["mode"], "RUNNING")

        unsupported = self.client.post("/api/control", json={"command": "UNKNOWN"}).get_json()
        self.assertEqual(unsupported["status"], "ignored")
        self.assertFalse(unsupported["applied"])
        self.assertEqual(unsupported["mode"], "RUNNING")

        pause = self.client.post("/api/control", json={"command": "PAUSE"}).get_json()
        self.assertTrue(pause["applied"])
        self.assertEqual(pause["mode"], "PAUSED")

    def test_export_report_is_an_excel_file(self):
        self.assertEqual(self.client.get("/api/export_report").status_code, 404)  # nothing produced yet
        with self.client.session_transaction() as sess:
            state = line_sim.new_state(0.0)
            sess["line"] = line_sim.apply_command(state, "START", __import__("time").time() - 20)
        response = self.client.get("/api/export_report")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data[:2], b"PK")
        import io
        import zipfile

        with zipfile.ZipFile(io.BytesIO(response.data)) as workbook:
            self.assertIsNone(workbook.testzip())
            self.assertIn("xl/worksheets/sheet1.xml", workbook.namelist())
            self.assertIn("xl/worksheets/sheet2.xml", workbook.namelist())
            self.assertIn("xl/worksheets/sheet3.xml", workbook.namelist())
            self.assertIn("xl/charts/chart1.xml", workbook.namelist())
            self.assertIn("xl/charts/chart2.xml", workbook.namelist())
            self.assertIn(
                b"NOT REAL PLANT DATA",
                workbook.read("xl/sharedStrings.xml"),
            )

    def test_index_mounts_the_3d_twin_with_fallback(self):
        html = self.client.get("/").data
        self.assertIn(b'id="line-twin"', html)
        self.assertIn(b'id="twin-fallback"', html)
        self.assertIn(b"/line/static/line3d.js", html)

    def test_nexusena_hmi_keeps_live_bindings_and_provenance_visible(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        html = page.get_data(as_text=True)
        for expected in (
            "SIMULATED PRODUCTION DATA",
            "Demo OEE · Simulated",
            "Demo Net Profit",
            "Simulated Net Profit Trend",
            "OEE Factors · Simulated Line",
            "Availability', 'Performance', 'Quality",
            'id="telemetry-status"',
            "Last API response:",
            "Data unavailable — check the demo connection",
            "profitChart.data.datasets[0].data.push(data.net_profit)",
            "oeeChart.data.datasets[0].data = [data.availability, data.performance, data.quality]",
            'href="/api/export_report"',
            'href="/case-study"',
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, html)

    def test_nexusena_portfolio_quality_design_is_served_by_the_real_hmi(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn("NEXUSENA / QUALITY INTELLIGENCE", html)
        self.assertIn('href="/line/static/nexusena-premium.css"', html)
        self.assertIn("PRODUCTION QUALITY KPIs", html)
        self.assertIn("DIGITAL TWIN", html)
        self.assertIn("SIMULATED PRODUCTION LINE", html)
        response = self.client.get("/line/static/nexusena-premium.css")
        self.assertEqual(response.status_code, 200)
        css = response.get_data(as_text=True)
        for color in ("#071829", "#4ea8ff", "#8f9bff"):
            self.assertIn(color, css)
        self.assertIn("@media (max-width: 780px)", css)
        self.assertIn("overflow-y: auto !important;", css)
        self.assertIn("body { display: block !important; }", css)
        self.assertIn("overflow-x: hidden !important;", css)
        self.assertIn("prefers-reduced-motion", css)
        self.assertIn('#status_val[data-state="RUNNING"]', css)
        self.assertIn('#status_val[data-state="ESTOP"]', css)
        self.assertIn('.kpi-card:nth-child(5) .kpi-val', css)
        self.assertIn('statusEl.dataset.state = data.system_mode', html)
        self.assertIn("dashboardPollInFlight = true", html)
        self.assertIn("dashboardPollInFlight = false", html)
        self.assertIn("cache: 'no-store'", html)
        self.assertIn("esc(log.time)", html)
        self.assertIn("esc(log.id)", html)
        self.assertIn('id="profit-chart-empty"', html)
        self.assertIn("Waiting for the first simulated profit reading", html)
        self.assertIn("Awaiting simulated production events", html)
        self.assertIn("profitEmpty.hidden = true", html)
        self.assertIn('id="nexusena-command-status"', html)
        self.assertIn("if (!response.ok) throw new Error('Control HTTP '", html)
        self.assertIn("NOT ACCEPTED · CHECK DEMO CONNECTION", html)
        self.assertIn("lastCommandId", html)
        self.assertIn("result.status === 'ok' && result.applied === true", html)
        self.assertIn("NOT APPLIED · CURRENT MODE:", html)
        self.assertIn("EMERGENCY STOP LATCHED · RESET REQUIRED", html)
        for id in ("val_oee", "val_profit", "val_total", "val_ok", "val_nok"):
            self.assertIn(f'id="{id}" data-loading="true">—</div>', html)
        self.assertIn("removeAttribute('data-loading')", html)

    def test_nexusena_hmi_stylesheet_is_served(self):
        response = self.client.get("/line/static/line3d.css")
        self.assertEqual(response.status_code, 200)
        css = response.get_data(as_text=True)
        self.assertIn("--blue: #4ea8ff", css)
        self.assertIn("--purple: #8f9bff", css)
        self.assertIn(".data-provenance", css)
        self.assertIn("@media (max-width: 780px)", css)
        self.assertIn(".data-provenance #telemetry-status", css)

    def test_twin_assets_are_served(self):
        for asset in ("line3d.js", "line3d.css"):
            response = self.client.get(f"/line/static/{asset}")
            self.assertEqual(response.status_code, 200, asset)
            response.close()


if __name__ == "__main__":
    unittest.main()
