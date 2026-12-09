# REQreate map - how to walk it

A map of the REQreate generator for agents and people who will edit it. The code in `REQreate/` is the source of truth; cards cite it and never restate it. Task routing lives in the root [AGENTS.md](../AGENTS.md).

| Folder | What it holds |
|---|---|
| [objects/](objects/CONTEXT.md) | one card per noun, in six clusters, each with a generated `_index.md` |
| [processes/](processes/CONTEXT.md) | one card per movement that really runs |
| [effects/](effects/CONTEXT.md) | if you change X, which cards to open |
| `_meta/schema.md` | the closed list of card types and fields |
| `_templates/` | blank cards: a new card is a copy |
| `_tools/` | `index.py` rebuilds each `_index.md`; `links.py` checks links |

Walk: AGENTS.md, a cluster's `_index.md`, then one card. Do not load whole folders.

## Universes

| Universe | Meaning |
|---|---|
| **live** | In force. Implement and cite against these. |
| **leftover** | Still present, no longer the main path (HPC entry points, one-off scripts). Touch only if in scope. |
| **ghost** | Named but not really wired. Do not build on these. |

## Status

`status:` in each card: `stub` (named, not filled), `verified` (with date, commit and `path:line` citations), or `stale`. After changing cards run `python -I map/_tools/index.py map/objects/<cluster>`; never edit `_index.md` by hand.

## Rules

- Code wins. If a card and the code disagree, fix the card.
- First-order effects only under "If you change this".
- HPC job scripts outside the repo hardcode paths into it. Moving files breaks them; update those scripts with the next job.
- Check with `python -I map/_tools/links.py map`.
