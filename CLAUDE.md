# nematocyte

A configuration library for Python programs: a replacement for Hydra with
fewer features and more focus on usability.

## Where the design is

The markdown files in `design/` contain the specification.

If the documents do not cover something, or a decision turns out not to work
when implemented, stop and ask. Do not settle it silently in the code. When
a decision changes, update the design document in the same change, so the
documents stay true.

## The example

`example/` is a complete project that uses nematocyte, with its own
`pyproject.toml`; `python main.py` and `pytest` have to work there as its
README describes. Its tests run from inside `example/`. It is GPL-licensed
while the library is MIT, so do not copy code from it into `src/`.

## Checks

Everything is run through uv, and everything that CI runs
(`.github/workflows/ci.yml`) has to pass before work is reported as done.

Do not run pytest as a background job of a shell script (`pytest &`), for
example to run several suites at once. A shell starts such jobs with SIGINT
ignored, and the tests that send Ctrl-C, such as
`test_ctrl_c_ends_the_running_job_and_starts_no_other`, then fail although
nothing is wrong. Run each suite in the foreground of its own command
instead; separate commands can run in parallel.

Do not loosen the ruff or ty configuration in `pyproject.toml` to make an
error go away; fix the code, or ask. `ruff format` also formats the Python
code blocks in the Markdown files.

## Typing

The public API has to be understood by every type checker, not only ty:

- Use only standard typing features. No plugin for any checker, and nothing
  that only one checker understands.
- The API that carries the most type information has to work in all of
  them: the unions with `nematocyte.Option`, the
  `@nematocyte.main(Config, ...)` decorator, which lets a checker verify
  that the function takes `Config`, and `nematocyte.compose`, which returns
  an instance of the class it is given.
- `tests/typing_samples.py` holds API usage samples with
  `typing.assert_type`; extend it with the API, and check it with ty,
  pyright and mypy.

## Tests

- Write tests along with the code, not at the end.
- Each "Decided" rule and each results table in the design documents should
  be covered by a test.
- Error messages are part of the product. Test that an error names the key,
  the file and the class involved; the exact wording is free.
- Launchers and sweepers need tests that run without a SLURM cluster.

## Working in this repository

- Commit and push only when asked.

## Merging pull requests

Merge only when asked, and only once CI has passed on the pull request:

- If it has just one commit and its branch is up to date with `main`,
  fast-forward `main` to the branch locally (`git merge --ff-only`) and push
  `main`.
- Otherwise, use a merge commit (`gh pr merge --merge`). Do not squash or
  rebase, since that rewrites the commits.

Then delete the local branch. GitHub deletes the remote branch itself.

Before merging, consider whether the commits of the branch are worth keeping
as they are. If later commits undo or rename much of what earlier ones added,
suggest squashing those on the branch, and keeping separate changes in
separate commits. This is a suggestion, not a rule: a few small fixes do not
need it. It rewrites the branch, so ask before the force push, check that the
final files stay the same, and run the tests on each new commit.

## Releasing

A pull request that makes something that worked before stop working, or
work differently, gets the label "Breaking" when it is opened
(`gh pr create --label Breaking`), with a "Breaking change" section in its
description that says how to migrate. A release with a breaking change
bumps the minor version (0.4.2 to 0.5.0); one without bumps the patch
version.

A pull request that deprecates something, which still works but gives a
`DeprecationWarning`, gets the label "Deprecation" when it is opened, and
its description says what to use instead. A deprecation alone is not a
breaking change; removing what was deprecated is one.

The breaking changes and deprecations since the last release are the merged
pull requests with one of these labels whose merge commit is not in the last
release's tag. Run this before writing the release notes, and list what it
finds under "Breaking changes" and "Deprecations". A search by date gets a
pull request merged on the day of a release wrong, so this checks ancestry
instead:

```bash
git fetch --tags
last=$(git describe --tags --abbrev=0 origin/main)
for label in Breaking Deprecation; do
  gh pr list --state merged --label "$label" --limit 200 \
    --json number,title,mergeCommit \
    --jq '.[] | "\(.number) \(.mergeCommit.oid) \(.title)"' |
  while read -r n oid title; do
    git merge-base --is-ancestor "$oid" "$last" || echo "$label: #$n $title"
  done
done
```

A push to `main` needs CI to pass, so a release goes through a pull request:

1. Bump the version with `uv version X.Y.Z --no-sync`, and update the
   example's lock file with `uv lock` in `example/`. The diff is one line
   each in `pyproject.toml`, `uv.lock` and `example/uv.lock`.
2. Commit it as "Bump version to X.Y.Z" on a new branch, push the branch,
   and open a pull request.
3. Once CI has passed on the pull request, fast-forward `main` to the
   branch locally (`git merge --ff-only`) and push `main`.
4. Create a draft release with `gh release create vX.Y.Z --draft --target
   <full SHA of the bump commit>`. Write the notes by hand, in the style of
   the releases before (look at them with `gh release view`): a summary,
   then sections such as "Breaking changes" with migration steps, "New
   features", "Deprecations", "Fixes" and "Other changes", each item with
   its pull request number.

Do not create or push the tag. Publishing the draft on GitHub creates it,
and the tag starts `release.yml`, which publishes to PyPI.

## Avoid LLMisms in writing.

- Avoid mannered prose. Mannered prose substitutes metaphor and flourish for
  direct statement. Instead of "a parameter worth varying," the mannered writer
  produces "a dial worth turning." Instead of "this point still matters," they
  write "this point earns its keep." The phrases exist to display the writer,
  not to convey the idea, and readers can tell. That is why mannered prose
  irritates: it makes the reader work harder so the writer can perform. It is
  also imprecise. Metaphors drag in connotations the writer did not choose and
  cannot control. The fix is to say what you mean. When a literal phrase is
  available, use it.
- Be specific, not poetic. When writing material that faces a human or the
  user, write plainly, simply, concretely, to be understood by a human who does
  not have your context loaded.  Spell it out.  Use exact words instead of
  vague ones.  Expand the sentence.  Include the context.  Move down the ladder
  of abstraction.  Delete your darlings and eyeball kicks.  Optimizing for
  poetry inevitably comes at the expense of optimizing for semantics, and the
  words come out correspondingly vague and general so that poetic words and
  turns can be substituted.  Look for exact, illuminating, non-poetic words at
  just the right level of abstraction.  That is excellence.  To convey just the
  right semantic information is its own beauty.
