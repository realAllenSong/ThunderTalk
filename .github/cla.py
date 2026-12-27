#!/usr/bin/env python3
"""Has everyone who wrote a pull request signed CLA.md? Run by the CLA workflow, standard library only.

    python3 .github/cla.py              look at every open pull request
    python3 .github/cla.py --dry-run    the same, only saying what it would do (--pr N: just that one, open or not)

Each pull request gets a commit status named cla (or $CLA_STATUS, the name a rule on main waits for) and, while a signature is missing, one comment that says how to sign.
Signing is posting SENTENCE as a comment. Signatures are kept in signatures/cla.json (or $CLA_FILE) on the cla-signatures
branch, which is made when the first one arrives, in the format of the CLA Assistant action that did this before. Every run looks at all open pull requests afresh, so a run that
was missed or cancelled loses nothing. Nothing from a pull request is ever checked out or run."""
import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

SENTENCE = "I have read the CLA Document and I hereby sign the CLA"
BRANCH, FILE, STATUS = "cla-signatures", os.environ.get("CLA_FILE") or "signatures/cla.json", os.environ.get("CLA_STATUS") or "cla"
NO_NEED = {"realallensong", "claude", "dependabot[bot]", "renovate[bot]", "github-actions[bot]"}
MARK = "<!-- cla -->"


class Failed(Exception):
    def __init__(self, code, text):
        super().__init__(f"GitHub answered {code}: {text[:300]}")
        self.code = code


class GitHub:
    def __init__(self, repo, token):
        self.base, self.token = f"https://api.github.com/repos/{repo}", token

    def call(self, method, path, body=None):
        request = urllib.request.Request(self.base + path, method=method, data=None if body is None else json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "cla-check"})
        try:
            with urllib.request.urlopen(request, timeout=30) as answer:
                return json.loads(answer.read() or b"null")
        except urllib.error.HTTPError as e:
            raise Failed(e.code, e.read().decode(errors="replace")) from None

    def every(self, path):
        page, found = 1, []
        while True:
            some = self.call("GET", f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
            found += some
            if len(some) < 100:
                return found
            page += 1


def is_signature(text):
    """The sentence and nothing else; capitals, spacing and a full stop do not matter. A quoted sentence is not a signature."""
    return re.sub(r"\s+", " ", text or "").strip().rstrip(".").casefold() == SENTENCE.casefold()


def authors(gh, pr):
    """Everyone who has to have signed: {id: login}, and the names of commits that belong to no GitHub account."""
    people, unknown = {pr["user"]["id"]: pr["user"]["login"]}, set()
    commits = gh.every(f"/pulls/{pr['number']}/commits")
    for c in commits:
        if c.get("author"):
            people[c["author"]["id"]] = c["author"]["login"]
        else:
            unknown.add(c["commit"]["author"]["name"])
    if len(commits) >= 250:     # GitHub lists no more than that
        unknown.add("authors beyond the first 250 commits")
    return {i: n for i, n in people.items() if n.casefold() not in NO_NEED}, sorted(unknown)


def signatures(gh):
    """The signed list and the version of the file it came from."""
    try:
        f = gh.call("GET", f"/contents/{FILE}?ref={BRANCH}")
    except Failed as e:
        if e.code != 404:
            raise
        return [], None
    return json.loads(base64.b64decode(f["content"]))["signedContributors"], f["sha"]


def make_branch(gh):
    """A branch with a history of its own that holds nothing but signatures."""
    try:
        gh.call("GET", f"/git/ref/heads/{BRANCH}")
    except Failed as e:
        if e.code != 404:
            raise
        tree = gh.call("POST", "/git/trees", {"tree": [{"path": "README.md", "mode": "100644", "type": "blob", "content": f"Who signed CLA.md: `{FILE}`\n"}]})
        commit = gh.call("POST", "/git/commits", {"message": "Branch for CLA signatures", "tree": tree["sha"], "parents": []})
        gh.call("POST", "/git/refs", {"ref": f"refs/heads/{BRANCH}", "sha": commit["sha"]})


def record(gh, new, number):
    """Adds signatures. Someone else may have added one meanwhile: then read again and add to that."""
    for attempt in range(5):
        old, sha = signatures(gh)
        have = {s["id"] for s in old}
        add = [s for s in new if s["id"] not in have]
        if not add:
            return
        text = json.dumps({"signedContributors": old + add}, indent=2, ensure_ascii=False) + "\n"
        body = {"message": f"{', '.join(s['name'] for s in add)} signed the CLA in #{number}", "branch": BRANCH, "content": base64.b64encode(text.encode()).decode()}
        try:
            if not sha:
                make_branch(gh)
            gh.call("PUT", f"/contents/{FILE}", {**body, **({"sha": sha} if sha else {})})
            return
        except Failed as e:
            if e.code not in (409, 422) or attempt == 4:
                raise
            time.sleep(1 + attempt)


def ask(missing, unknown, repo):
    lines = [MARK, "Thanks for your pull request. Before it can be merged, please read the "
             f"[Contributor License Agreement](https://github.com/{repo}/blob/main/CLA.md) and sign it by posting the comment below. You only sign once.",
             "", "```", SENTENCE, "```"]
    if missing:
        lines += ["", "Not signed yet: " + ", ".join(f"@{n}" for n in missing)]
    if unknown:
        lines += ["", "Commits that belong to no GitHub account: " + ", ".join(f"`{n.replace('`', '')}`" for n in unknown)
                  + ". [Add the commit's email address to your account](https://docs.github.com/account-and-profile/how-tos/email-preferences/adding-an-email-address-to-your-github-account)."]
    return "\n".join(lines)


def look_at(gh, pr, repo, dry):
    """One pull request; returns whether everyone has signed."""
    number, sha = pr["number"], pr["head"]["sha"]
    people, unknown = authors(gh, pr)
    signed = {s["id"] for s in signatures(gh)[0]}
    comments = gh.every(f"/issues/{number}/comments")
    new = {}
    for c in comments:
        who = c["user"] or {}
        if who.get("id") in people and who["id"] not in signed and is_signature(c["body"]):
            new.setdefault(who["id"], dict(name=who["login"], id=who["id"], comment_id=c["id"], created_at=c["created_at"],
                                           repoId=pr["base"]["repo"]["id"], pullRequestNo=number))
    missing = sorted(n for i, n in people.items() if i not in signed and i not in new)
    fine = not missing and not unknown
    print(f"#{number}: signed now {[s['name'] for s in new.values()]}, missing {missing}, no account {unknown}")
    if dry:
        return fine
    if new:
        record(gh, list(new.values()), number)

    mine = next((c for c in comments if (c["user"] or {}).get("login") == "github-actions[bot]" and MARK in (c["body"] or "")), None)
    text = f"{MARK}\nAll contributors have signed the CLA. Thank you." if fine else ask(missing, unknown, repo)
    if mine and mine["body"].strip() != text:
        gh.call("PATCH", f"/issues/comments/{mine['id']}", {"body": text})
    elif not mine and not fine:
        gh.call("POST", f"/issues/{number}/comments", {"body": text})

    state, words = ("success", "Everyone has signed") if fine else ("failure", "Waiting for a signature, see the comment")
    now = next((s for s in gh.call("GET", f"/commits/{sha}/status")["statuses"] if s["context"] == STATUS), None)
    if not now or now["state"] != state:
        gh.call("POST", f"/statuses/{sha}", {"state": state, "context": STATUS, "description": words, "target_url": f"https://github.com/{repo}/blob/main/CLA.md"})
    return fine


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--pr", type=int)
    a = p.parse_args()
    repo = os.environ["GITHUB_REPOSITORY"]
    gh = GitHub(repo, os.environ["GITHUB_TOKEN"])
    prs = [gh.call("GET", f"/pulls/{a.pr}")] if a.pr else gh.every("/pulls?state=open")
    print(f"{len(prs)} pull request(s) to look at")
    broken = 0
    for pr in prs:      # one that cannot be read must not keep the others waiting
        try:
            look_at(gh, pr, repo, a.dry_run)
        except Exception as e:
            broken += 1
            print(f"::error::#{pr['number']}: {e}")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
