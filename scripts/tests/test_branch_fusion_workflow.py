"""Static contract for branch-fusion's push credential.

The two jobs that push (`release`, `advance`) must use a GitHub App token
with Contents+Workflows write, because `GITHUB_TOKEN` cannot be granted
workflow permission and GitHub refuses its pushes touching
`.github/workflows/`. Their own `GITHUB_TOKEN` stays `contents: read`, and
the test jobs never receive the App key or persist credentials.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/branch-fusion.yml"
APP_TOKEN_ACTION = "actions/create-github-app-token"
APP_TOKEN_SHA = "acaece7d8da19e4b5d04e168913c70a76932682e"
APP_TOKEN_USE = f"{APP_TOKEN_ACTION}@{APP_TOKEN_SHA}"
WRITE_JOBS = ("release", "advance")
READ_ONLY_JOBS = ("gate", "candidate")
SHA_PIN = re.compile(r"^[^@]+@[0-9a-f]{40}$")
APP_INPUTS = {
    "client-id": "${{ secrets.CI_APP_CLIENT_ID }}",
    "private-key": "${{ secrets.CI_APP_PRIVATE_KEY }}",
    "owner": "aviallon",
    "repositories": "vllm",
}


def load_workflow() -> dict[str, Any]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def steps_using(job: dict[str, Any], action: str) -> list[dict[str, Any]]:
    return [
        step
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith(action + "@")
    ]


def validate(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    top = doc.get("permissions") or {}
    if top != {"contents": "read"}:
        errors.append(f"workflow permissions must be contents: read, got {top!r}")
    if "workflows" in top:
        errors.append("workflow permissions must not request workflows: write")

    jobs = doc.get("jobs") or {}
    minting = [
        name
        for name, job in jobs.items()
        if steps_using(job, APP_TOKEN_ACTION)
    ]
    if sorted(minting) != sorted(WRITE_JOBS):
        errors.append(
            f"only {sorted(WRITE_JOBS)} may mint the App token, got {sorted(minting)}"
        )

    for name in WRITE_JOBS:
        job = jobs.get(name) or {}
        permissions = job.get("permissions") or {}
        if permissions != {"contents": "read"}:
            errors.append(
                f"{name}: GITHUB_TOKEN permissions must stay contents: read, "
                f"got {permissions!r}"
            )
        if "workflows" in permissions:
            errors.append(f"{name}: permissions: workflows is not a GITHUB_TOKEN right")
        dumped = yaml.safe_dump(job)
        for forbidden in ("github.token", "secrets.GITHUB_TOKEN", "GITHUB_TOKEN"):
            if forbidden in dumped:
                errors.append(f"{name}: must not push with the default token ({forbidden})")

        app_steps = steps_using(job, APP_TOKEN_ACTION)
        if len(app_steps) != 1:
            errors.append(f"{name}: expected one {APP_TOKEN_ACTION} step, got {len(app_steps)}")
            continue
        app_step = app_steps[0]
        uses = str(app_step.get("uses", ""))
        if uses != APP_TOKEN_USE or not SHA_PIN.match(uses):
            errors.append(
                f"{name}: App action must be pinned to {APP_TOKEN_USE}, got {uses!r}"
            )
        with_ = app_step.get("with") or {}
        for key, expected in APP_INPUTS.items():
            if with_.get(key) != expected:
                errors.append(
                    f"{name}: App action input {key!r} must be {expected!r}, "
                    f"got {with_.get(key)!r}"
                )
        if "app-id" in with_:
            errors.append(
                f"{name}: App action input 'app-id' is deprecated; use 'client-id'"
            )
        step_id = app_step.get("id")
        if not step_id:
            errors.append(f"{name}: App token step needs an id")
            continue

        checkouts = steps_using(job, "actions/checkout")
        if len(checkouts) != 1:
            errors.append(f"{name}: expected one actions/checkout, got {len(checkouts)}")
            continue
        checkout = checkouts[0]
        checkout_with = checkout.get("with") or {}
        expected_token = f"${{{{ steps.{step_id}.outputs.token }}}}"
        if checkout_with.get("token") != expected_token:
            errors.append(
                f"{name}: checkout must use the App token {expected_token!r}, "
                f"got {checkout_with.get('token')!r}"
            )
        if checkout_with.get("persist-credentials") is not True:
            errors.append(f"{name}: checkout must persist the App token for git push")

        step_list = job.get("steps", [])
        app_index = step_list.index(app_step)
        checkout_index = step_list.index(checkout)
        if app_index > checkout_index:
            errors.append(f"{name}: the App token must be minted before checkout")

    for name in READ_ONLY_JOBS:
        job = jobs.get(name) or {}
        permissions = job.get("permissions") or {}
        if permissions != {"contents": "read"}:
            errors.append(f"{name}: must stay contents: read, got {permissions!r}")
        if steps_using(job, APP_TOKEN_ACTION):
            errors.append(f"{name}: must not mint the App token")
        if "secrets." in yaml.safe_dump(job):
            errors.append(f"{name}: must not read any secret")
        checkouts = steps_using(job, "actions/checkout")
        if not checkouts:
            errors.append(f"{name}: missing checkout")
        for checkout in checkouts:
            with_ = checkout.get("with") or {}
            if with_.get("persist-credentials") is not False:
                errors.append(f"{name}: checkout must keep persist-credentials: false")

    report = jobs.get("report") or {}
    report_permissions = report.get("permissions") or {}
    if report_permissions != {"issues": "write", "contents": "read"}:
        errors.append(f"report: permissions changed unexpectedly: {report_permissions!r}")
    if steps_using(report, APP_TOKEN_ACTION):
        errors.append("report: must not mint the App token")
    report_steps = report.get("steps", [])
    inference_steps = [
        step
        for step in report_steps
        if "JUSTAI_INFERENCE_TOKEN" in yaml.safe_dump(step.get("env") or {})
    ]
    if len(inference_steps) != 1:
        errors.append("report: JUSTAI_INFERENCE_TOKEN must stay in exactly one step")
    issue_step = [
        step
        for step in report_steps
        if (step.get("env") or {}).get("GH_TOKEN") == "${{ github.token }}"
    ]
    if len(issue_step) != 1:
        errors.append("report: issue writes must still use the job GITHUB_TOKEN")

    for name, artifact in (
        ("release", "release-state"),
        ("gate", "gate-report"),
        ("candidate", "candidate-report"),
    ):
        uploads = steps_using(jobs.get(name) or {}, "actions/upload-artifact")
        if not any((step.get("with") or {}).get("name") == artifact for step in uploads):
            errors.append(f"{name}: upload-artifact {artifact!r} is missing")

    return errors


def mutated(mutate) -> dict[str, Any]:
    doc = copy.deepcopy(load_workflow())
    mutate(doc)
    return doc


def test_the_workflow_contract_holds() -> None:
    errors = validate(load_workflow())
    assert errors == [], "\n".join(errors)


def test_all_uses_are_pinned_by_sha() -> None:
    for job_name, job in load_workflow()["jobs"].items():
        for step in job.get("steps", []):
            uses = step.get("uses")
            if uses:
                assert SHA_PIN.match(uses), f"{job_name}: floating action {uses}"


def test_a_floating_app_action_tag_is_refused() -> None:
    def mutate(doc: dict[str, Any]) -> None:
        for step in doc["jobs"]["advance"]["steps"]:
            if str(step.get("uses", "")).startswith(APP_TOKEN_ACTION + "@"):
                step["uses"] = APP_TOKEN_ACTION + "@v3"

    errors = validate(mutated(mutate))
    assert any("pinned" in error for error in errors)


def test_a_job_falling_back_to_the_default_token_is_refused() -> None:
    def mutate(doc: dict[str, Any]) -> None:
        for step in doc["jobs"]["release"]["steps"]:
            if str(step.get("uses", "")).startswith("actions/checkout@"):
                step["with"]["token"] = "${{ github.token }}"

    errors = validate(mutated(mutate))
    assert any("checkout must use the App token" in error for error in errors)


def test_the_deprecated_app_id_input_is_refused() -> None:
    def mutate(doc: dict[str, Any]) -> None:
        for job_name in WRITE_JOBS:
            for step in doc["jobs"][job_name]["steps"]:
                if str(step.get("uses", "")).startswith(APP_TOKEN_ACTION + "@"):
                    with_ = step["with"]
                    with_["app-id"] = with_.pop("client-id")
                    with_["app-id"] = "${{ secrets.CI_APP_ID }}"

    errors = validate(mutated(mutate))
    assert any("deprecated" in error and "app-id" in error for error in errors)


def test_reintroducing_contents_write_is_refused() -> None:
    def mutate(doc: dict[str, Any]) -> None:
        doc["jobs"]["release"]["permissions"]["contents"] = "write"

    errors = validate(mutated(mutate))
    assert any("GITHUB_TOKEN permissions must stay contents: read" in error for error in errors)
