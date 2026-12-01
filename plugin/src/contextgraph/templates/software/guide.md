# Modelling guide

- A rule that holds for the whole project belongs to the project node; a rule for one part
  belongs to that component. When in doubt, choose the most specific node that was named.
- Create a component only for something with its own code (directory, package, service).
  Topics such as "tests", "the API" or "naming" are aspects, not components.
- Prefer the most specific aspect. `Convention` is only for working rules that fit nowhere else.
- External libraries and services are `tool` nodes; whether we use, prefer or forbid them
  is stated on the project or component (`Uses`, `Preferred Library`, `Forbidden Library`).
- One-off instructions for the current task are not durable statements.
