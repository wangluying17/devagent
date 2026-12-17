import json
import os
import sys

import pytest


REPORT_PREFIX = "DEVAGENT_PYTEST_REPORT_V1:"

MAX_CASES = 200
MAX_COLLECTION_EVENTS = 200
MAX_REPORT_BYTES = 96 * 1024
MAX_NODEID_LENGTH = 512
MAX_DETAIL_LENGTH = 512


def detail(report):
    if report.passed:
        return ""

    return str(
        report.longrepr or ""
    )[:MAX_DETAIL_LENGTH]


class ResultCollector:

    def __init__(self):
        self.collected = []
        self.reports = {}
        self.collection = []
        self.finished = False
        self.overflow = False

    def pytest_collection_finish(self, session):
        nodeids = [
            item.nodeid
            for item in session.items
        ]

        if (
            len(nodeids) > MAX_CASES
            or len(set(nodeids)) != len(nodeids)
            or any(
                len(nodeid) > MAX_NODEID_LENGTH
                for nodeid in nodeids
            )
        ):
            self.overflow = True

            pytest.exit(
                "devagent collection limit exceeded"
            )

        self.collected = nodeids
        self.finished = True

    def pytest_collectreport(self, report):
        if report.passed:
            return

        nodeid = report.nodeid or "."

        if (
            len(self.collection)
            >= MAX_COLLECTION_EVENTS
            or len(nodeid) > MAX_NODEID_LENGTH
        ):
            self.overflow = True
            return

        self.collection.append({
            "nodeid": nodeid,
            "outcome": (
                "error"
                if report.failed
                else "skipped"
            ),
            "phase": "collect",
            "exception": "",
            "detail": detail(report),
        })

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(
        self,
        item,
        call,
    ):
        outcome = yield

        report = outcome.get_result()

        report.devagent_exception = (
            call.excinfo.typename[:128]
            if call.excinfo is not None
            else ""
        )

    def pytest_runtest_logreport(self, report):
        if (
            len(report.nodeid)
            > MAX_NODEID_LENGTH
        ):
            self.overflow = True
            return

        if (
            report.nodeid not in self.reports
            and len(self.reports) >= MAX_CASES
        ):
            self.overflow = True
            return

        phases = self.reports.setdefault(
            report.nodeid,
            {},
        )

        if report.when in phases:
            self.overflow = True
            return

        phases[report.when] = {
            "outcome": report.outcome,
            "exception": getattr(
                report,
                "devagent_exception",
                "",
            ),
            "detail": detail(report),
            "xfail": hasattr(
                report,
                "wasxfail",
            ),
        }

    def _case_result(self, nodeid):

        phases = self.reports.get(
            nodeid,
            {},
        )

        def build(
            outcome,
            phase="",
            event=None,
        ):
            event = event or {}

            return {
                "nodeid": nodeid,
                "outcome": outcome,
                "phase": phase,
                "exception": event.get(
                    "exception",
                    "",
                ),
                "detail": event.get(
                    "detail",
                    "",
                ),
            }

        setup = phases.get("setup")
        call = phases.get("call")
        teardown = phases.get("teardown")

        # incomplete execution is never counted as passed
        if setup is None or teardown is None:
            return build("not_run")

        for phase in ("setup", "teardown"):
            event = phases[phase]

            if event["outcome"] == "failed":
                return build(
                    "error",
                    phase,
                    event,
                )

        if (
            call is not None
            and call["outcome"] == "failed"
        ):
            return build(
                "failed",
                "call",
                call,
            )

        for phase in ("setup", "call", "teardown"):
            event = phases.get(phase)

            if (
                event is not None
                and event["outcome"] == "skipped"
            ):
                return build(
                    "skipped",
                    phase,
                    event,
                )

        if call is None:
            return build("not_run")

        if (
            call["outcome"] == "passed"
            and call["xfail"]
        ):
            return build(
                "xpassed",
                "call",
                call,
            )

        if all(
            phases[phase]["outcome"] == "passed"
            for phase in ("setup", "call", "teardown")
        ):
            return build(
                "passed",
                "call",
            )

        return build("not_run")

    def payload(self, exit_code):
        if (
            self.overflow
            or set(self.reports)
            - set(self.collected)
        ):
            return {
                "version": 1,
                "overflow": True,
            }

        return {
            "version": 1,
            "exit_code": exit_code,
            "collection_finished": self.finished,
            "cases": [
                self._case_result(nodeid)
                for nodeid in self.collected
            ],
            "collection": self.collection,
        }


def main():
    # ignore inherited pytest options
    os.environ.pop(
        "PYTEST_ADDOPTS",
        None,
    )

    os.environ.pop(
        "PYTEST_PLUGINS",
        None,
    )

    os.environ[
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD"
    ] = "1"

    # allow imports from the read-only source workspace
    sys.path.insert(
        0,
        "/workspace",
    )

    collector = ResultCollector()

    exit_code = int(
        pytest.main(
            [
                "-c",
                "/opt/devagent/pytest.ini",
                "--rootdir=/workspace",
                "--confcutdir=/workspace",
                "-p",
                "no:cacheprovider",
                "-q",
                "--tb=short",
                "--color=no",
                "/workspace",
            ],
            plugins=[collector],
        )
    )

    payload = collector.payload(
        exit_code
    )

    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    if len(encoded.encode("utf-8")) > MAX_REPORT_BYTES:
        encoded = json.dumps({
            "version": 1,
            "overflow": True,
        })

    # keep the structured report on a separate output line
    print(
        "\n" + REPORT_PREFIX + encoded,
        flush=True,
    )

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())