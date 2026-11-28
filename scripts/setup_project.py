"""Bootstrap the organization GitHub Projects board with the authenticated gh CLI."""
import json
import subprocess

OWNER = "MSalh-CS-3A"
REPO = OWNER + "/recursive-reasoning-scaling"
TITLE = "Recursive Reasoning Scaling"
# issue: (start, target, priority)
PLAN = {
    1: ("2026-11-28", "2026-11-29", "P0"),
    2: ("2026-11-29", "2026-12-01", "P0"),
    3: ("2026-11-29", "2026-12-01", "P0"),
    4: ("2026-12-02", "2026-12-04", "P0"),
    5: ("2026-12-05", "2026-12-07", "P0"),
    6: ("2026-12-07", "2026-12-09", "P0"),
    7: ("2026-12-10", "2026-12-12", "P0"),
    8: ("2026-12-12", "2026-12-15", "P0"),
    9: ("2026-12-10", "2026-12-15", "P0"),
    10: ("2026-11-29", "2026-12-09", "P1"),
    11: ("2026-12-19", "2026-12-24", "P2"),
    12: ("2026-12-10", "2026-12-30", "P0"),
    13: ("2026-11-28", "2026-11-29", "P0"),
    14: ("2026-11-28", "2026-11-29", "P0"),
}

WORKSTREAMS = {1: "Foundation", 2: "Foundation", 3: "Foundation", 4: "Foundation", 5: "Research A", 6: "Research B", 7: "Research B", 8: "Joint research", 9: "Joint research", 10: "Joint research", 11: "Research A", 12: "Joint research", 13: "Foundation", 14: "Joint research"}

def gh(*args, parse=False):
    result = subprocess.run(["gh", "project", *map(str, args)], check=True, text=True, stdout=subprocess.PIPE)
    return json.loads(result.stdout) if parse else result.stdout

def main():
    projects = gh("list", "--owner", OWNER, "--limit", 100, "--format", "json", parse=True)["projects"]
    matches = [p for p in projects if p["title"] == TITLE and not p.get("closed", False)]
    if len(matches) > 1:
        raise RuntimeError("Multiple matching active projects; resolve manually.")
    project = matches[0] if matches else gh("create", "--owner", OWNER, "--title", TITLE, "--format", "json", parse=True)
    if project.get("public"):
        raise RuntimeError("Matching project is public; make it private before importing private repo issues.")
    number, project_id = project["number"], project["id"]
    print("Project:", project["url"], flush=True)
    gh("link", number, "--owner", OWNER, "--repo", REPO)
    fields = gh("field-list", number, "--owner", OWNER, "--limit", 100, "--format", "json", parse=True)["fields"]
    for name, kind in [("Start date", "DATE"), ("Target date", "DATE"), ("Priority", "SINGLE_SELECT"), ("Workstream", "SINGLE_SELECT")]:
        if not any(f["name"] == name for f in fields):
            options = {"Priority": "P0,P1,P2", "Workstream": "Foundation,Research A,Research B,Joint research"}
            extra = ["--single-select-options", options[name]] if kind == "SINGLE_SELECT" else []
            gh("field-create", number, "--owner", OWNER, "--name", name, "--data-type", kind, *extra)
    fields = {f["name"]: f for f in gh("field-list", number, "--owner", OWNER, "--limit", 100, "--format", "json", parse=True)["fields"]}
    priorities = {o["name"]: o["id"] for o in fields["Priority"]["options"]}
    streams = {o["name"]: o["id"] for o in fields["Workstream"]["options"]}
    items = gh("item-list", number, "--owner", OWNER, "--limit", 100, "--format", "json", parse=True)["items"]
    existing = {i.get("content", {}).get("url"): i for i in items if i.get("content")}
    status_field = fields.get("Status", {})
    todo = next((o["id"] for o in status_field.get("options", []) if o["name"].lower() in {"todo", "to do"}), None)
    for issue, (start, target, priority) in PLAN.items():
        url = f"https://github.com/{REPO}/issues/{issue}"
        is_new = url not in existing
        item = existing.get(url) or gh("item-add", number, "--owner", OWNER, "--url", url, "--format", "json", parse=True)
        args = ["item-edit", "--id", item["id"], "--project-id", project_id]
        for field, value in [("Start date", start), ("Target date", target)]:
            gh(*args, "--field-id", fields[field]["id"], "--date", value)
        gh(*args, "--field-id", fields["Priority"]["id"], "--single-select-option-id", priorities[priority])
        gh(*args, "--field-id", fields["Workstream"]["id"], "--single-select-option-id", streams[WORKSTREAMS[issue]])
        if is_new and todo:
            gh(*args, "--field-id", status_field["id"], "--single-select-option-id", todo)
        print(f"Configured issue #{issue}", flush=True)
    print("Open", project["url"], "and create Board/Roadmap views.")

if __name__ == "__main__":
    main()
