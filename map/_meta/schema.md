# Schema - card types and fields

Closed set. Cards are kebab-case `.md` files copied from `_templates/`.

| type | lives in | required frontmatter |
|---|---|---|
| object | `objects/<cluster>/` | type, cluster, universe, status, entity, description |
| process | `processes/` | type, status, consumes, produces, description |

- `universe`: live, leftover, ghost.
- `status`: stub, verified, stale. `verified` also needs `verified: <date> @ <commit>`.
- `entity`: repo-relative path of the owning file.
- `consumes` / `produces`: relative links to object cards.
- Clusters: network, config, requests, metrics, outputs, app.
