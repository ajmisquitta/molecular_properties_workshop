# Session log

One Markdown file per stage of the work with Claude, so that there is a record and so that comments can be made
next to the text they refer to.

**File names:** `NNN_YYYY-MM-DD-HHMM_topic.md`. NNN is a running index, the date and time are when the stage was
completed (local time), and the topic is a few words joined by hyphens.

**Each file has:** the request, what was done (with the points written into the notebooks that are worth checking),
the files and commits, and open questions.

## Commenting

Write a comment anywhere, in a log file or in a notebook copy (`notebooks/*_ajm.ipynb`), starting with the marker
`AJM:`. For example:

    AJM: this is too strong; GRAC does not make the HOMO exactly -I.

Then tell Claude that comments are in. Claude collects them with

    python scripts/collect_comments.py

and acts on them. When a comment is dealt with, Claude changes `AJM:` to `AJM (done):` and adds a line starting
with `Claude:` that says what was changed. `collect_comments.py` lists only the open comments; `--all` lists the
handled ones too.
