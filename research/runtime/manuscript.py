"""Lead's private working copy, separate from reviewed and signed artifacts."""

from copy import deepcopy


def _read_number(value):
    # Older OpenCode calls passed untyped draft options as decimal strings.
    if isinstance(value, str) and len(value) <= 12 and value.isascii() and value.isdecimal():
        return int(value)
    return value


def replace_fragment(text, edit, index):
    if not isinstance(edit, dict) or not all(isinstance(edit.get(k), str) for k in ("old", "new")):
        raise ValueError(f"Edit {index} needs old and new strings")
    old, new = edit["old"], edit["new"]
    # Line numbers drift after earlier edits. Only use them to distinguish
    # repeated fragments, never to replace text that differs from old.
    match = text.find(old)
    unique = bool(old) and match >= 0 and match == text.rfind(old)
    if "line" in edit or "end_line" in edit:
        lines = text.split("\n")
        start = edit.get("line")
        end = edit.get("end_line", start)
        if type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(lines):
            raise ValueError(f"Edit {index} requires 1 <= line <= end_line <= {len(lines)}")
        if not unique:
            selected = "\n".join(lines[start - 1:end])
            if selected == old:
                lines[start - 1:end] = [new]
                return "\n".join(lines)
            raise ValueError(f"Edit {index} needs the exact full lines {start}..{end} for a non-unique "
                             f"or missing fragment. Read draft(line={start}, end_line={end}).")
    if unique:
        return text.replace(old, new, 1)
    reason = "not found"
    if old and match >= 0:
        first_line = text.count("\n", 0, match) + 1
        reason = f"repeated from line {first_line}"
    raise ValueError(f"Edit {index} needs one unique exact match ({reason}). "
                     "Use draft(find=...) with a short literal fragment and copy raw text. "
                     "For repeated text specify full lines with line and end_line.")


class Manuscript:
    def __init__(self):
        self.revision = 0
        self.content = None

    def read(self, line=None, count=None, issue=None, end_line=None, revision=None, find=None):
        if self.content is None:
            if all(v is None for v in (line, count, issue, end_line, revision, find)):
                return dict(has_draft=False, revision=None, lines=0, sources=[], response_ids=[],
                            hint="Send the first manuscript_markdown to review.")
            raise ValueError("Send the first manuscript_markdown to review")
        if revision is not None:
            self.check_revision(_read_number(revision))
        line, count, end_line = map(_read_number, (line, count, end_line))
        if line is None and count is not None and end_line is None:
            line = 1
        lines = self.content["manuscript_markdown"].split("\n")
        replies = self.content["responses"]
        result = dict(has_draft=True, revision=self.revision, lines=len(lines), sources=self.content["sources"],
                      response_ids=list(replies) if isinstance(replies, dict) else [])
        if find is not None:
            if not isinstance(find, str) or not find.strip() or "\n" in find or "\r" in find:
                raise ValueError("Use a nonempty single-line literal for find")
            if count is not None or end_line is not None:
                raise ValueError("Use find with an optional starting line only")
            line = 1 if line is None else line
            if type(line) is not int or not 1 <= line <= len(lines):
                raise ValueError(f"Choose line 1..{len(lines)}")
            result["matches"] = []
            for i in range(line - 1, len(lines)):
                if find not in lines[i]:
                    continue
                if len(result["matches"]) == 10:
                    result["next"] = dict(revision=self.revision, find=find, line=i + 1)
                    break
                result["matches"].append(dict(line=i + 1, text=lines[i]))
        elif line is not None or count is not None or end_line is not None:
            if type(line) is not int or not 1 <= line <= len(lines):
                raise ValueError(f"Choose line 1..{len(lines)}")
            if end_line is not None:
                if count is not None or type(end_line) is not int or not line <= end_line <= len(lines):
                    raise ValueError(f"Use count or end_line ({line}..{len(lines)} inclusive), never both")
                count = end_line - line + 1
            if count is None:
                count = 10
            if type(count) is not int or count < 1:
                raise ValueError("Use a positive integer count")
            stop = min(line - 1 + count, len(lines))
            end = min(stop, line - 1 + 50)
            result.update(line=line, end_line=end, text="\n".join(lines[line - 1:end]))
            if end < stop:
                result["next"] = dict(revision=self.revision, line=end + 1, end_line=stop)
        if issue is not None:
            result["response"] = replies.get(issue) if isinstance(replies, dict) else None
        return deepcopy(result)

    def check_revision(self, revision):
        if type(revision) is not int or revision != self.revision:
            raise ValueError(f"Stale or invalid revision. Current revision={self.revision}. Use the integer revision returned by draft. Read draft before editing.")

    def update(self, args):
        """Resolve a complete snapshot atomically. Keep raw inserts for revalidation."""
        if "manuscript_markdown" in args:
            if "revision" in args or "edits" in args:
                if self.content is None:
                    raise ValueError("Send the first manuscript_markdown without revision or edits")
                raise ValueError(f"Send either manuscript_markdown alone or revision={self.revision} "
                                 "with optional edits. Remove manuscript_markdown to reuse the draft. "
                                 "No changes saved.")
            text = args["manuscript_markdown"]
            sources = args.get("sources", [])
            responses = args.get("responses", {})
        else:
            if self.content is None:
                raise ValueError("Write the full research report in manuscript_markdown")
            if "revision" not in args:
                raise ValueError(f'Missing revision. Include "revision": {self.revision} alongside edits or responses.')
            self.check_revision(args["revision"])
            text = self.content["manuscript_markdown"]
            sources = args.get("sources", self.content["sources"])
            edits = args.get("edits", [])
            if not isinstance(edits, list):
                raise ValueError('Send edits as one JSON array, e.g. "edits":[{"old":"before","new":"after"}]. '
                                 'Do not quote the array or append another object.')
            for index, edit in enumerate(edits, 1):
                try:
                    text = replace_fragment(text, edit, index)
                except ValueError as exc:
                    raise ValueError(f"{exc} No edits saved. Retry the batch with revision={self.revision}.") from exc
            responses = self.content["responses"]
            if "responses" in args:
                updates = args["responses"]
                if not isinstance(updates, dict):
                    raise ValueError("Send responses keyed by review issue ID")
                responses = dict(responses) if isinstance(responses, dict) else {}
                for uid, response in updates.items():
                    if response is None:
                        responses.pop(uid, None)
                    else:
                        responses[uid] = response
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Write the full research report in manuscript_markdown")
        if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
            raise ValueError("sources must be a list of published note names")
        snapshot = dict(manuscript_markdown=text, sources=sources, responses=responses)
        if snapshot != self.content:
            self.content = deepcopy(snapshot)
            self.revision += 1
        return self.content
