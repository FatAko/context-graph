# Scale test: open conflicts for human review

A random sample of the conflicts that were open at the end. Judge whether each one is a real
contradiction that a human should decide.

**1. contradiction** - two values without an explicit change
- meridian › Components › Login Service | Command (Run) = uvicorn login_service.app:app --reload :: The local Login Service dev server starts with uvicorn login_service.app:app --reload.
- meridian › Components › Login Service | Command (Run) = python -m login_service.serve --env local :: The Login Service runs locally with `python -m login_service.serve --env local`, which loads the local configuration profile.

**2. contradiction** - two values without an explicit change
- meridian › Components › Cart Service | Typing = Strict mypy :: Cart Service code must pass strict mypy checking with no untyped function definitions.
- meridian › Components › Cart Service | Typing = strict type checking :: Public interfaces of Cart Service must carry full type annotations, and the type checker must pass in strict mode in CI.

**3. contradiction** - two values without an explicit change
- meridian › Tools › Redis | Known Issue = Eviction policy volatile-lru can drop cart keys under memory pressure; workaround is to alert on used_memory. :: Redis uses the volatile-lru eviction policy, so cart keys can be dropped under memory pressure and the team alerts on used_memory as a workaround.
- meridian › Tools › Redis | Note = Eviction can drop reservations :: The checkout Redis cluster uses an allkeys-lru eviction policy, so reservation keys can disappear under memory pressure.

**4. contradiction** - two values without an explicit change
- meridian › Tools › Sentry | Purpose = Error tracking for production services :: Sentry is used to track production errors raised by Shipment Tracker and Carrier Adapter.
- meridian › Tools › Sentry | Purpose = Exception capture :: Sentry captures unhandled exceptions from all Meridian messaging services so that on-call engineers see failures without searching logs.
- meridian › Tools › Sentry | Purpose = Collect unhandled exceptions from Card Gateway and Refund Service :: Sentry collects unhandled exceptions from Card Gateway and Refund Service.

**5. contradiction** - two values without an explicit change
- meridian › Components › Label Printer | Logging = Printer serial in every job log :: Label Printer logs the printer serial number with every print job so that jobs can be traced to a device.
- meridian › Components › Label Printer | Logging = INFO per print job with shipment and printer IDs :: Label Printer logs each print job at INFO level with the shipment ID and the printer ID.

**6. contradiction** - two values without an explicit change
- meridian › Components › Push Dispatcher | Logging = One structured line per delivery attempt :: Push Dispatcher logs one structured line per delivery attempt containing a hash of the device token, never the raw token.
- meridian › Components › Push Dispatcher | Logging = Log token suffix only :: Push Dispatcher logs only the last four characters of a device token, so that full push identifiers never reach log storage.

**7. contradiction** - two values without an explicit change
- meridian › Components › Image Pipeline | Coverage = 80 :: Image Pipeline requires at least 80 percent line coverage, measured on every merge to the main branch.
- meridian › Components › Image Pipeline | Coverage = 75 :: Image Pipeline must keep line coverage at or above 75 percent because much of its code path depends on external image binaries.

**8. contradiction** - two values without an explicit change
- meridian › Components › Mail Composer | Convention = Golden HTML fixtures :: Mail Composer tests compare rendered HTML against golden fixtures stored beside the test module, and fixtures are regenerated only through the explicit make fixtures target.
- meridian › Components › Mail Composer | Test Convention = Golden files for rendering :: Mail Composer rendering tests compare output against golden HTML files stored under tests/fixtures and are regenerated only with an explicit update flag.

**9. contradiction** - two values without an explicit change
- meridian › Team › Marco Silva | Role = Staff engineer, category data :: Marco Silva is the staff engineer who leads data migrations for the category hierarchy.
- meridian › Team › Marco Silva | Role = Release manager :: Marco Silva is the release manager for the Catalog team and coordinates component deployments.

**10. contradiction** - two values without an explicit change
- meridian › Components › Login Service | Location = identity/login-service :: The Login Service source lives in the identity/login-service directory of the Meridian monorepo.
- meridian › Components › Login Service | Location = services/login in meridian-identity :: The Login Service lives in the services/login directory of the meridian-identity monorepo.

**11. contradiction** - two values without an explicit change
- meridian › Components › Event Collector | Logging = Log rejected batches at WARN :: Event Collector logs each rejected batch at WARN level with the request id and rejected event count, and never logs event payloads.
- meridian › Components › Event Collector | Logging = JSON lines via shared logger :: Event Collector writes structured JSON log lines through the shared logger and includes the tenant id and schema version in every record.

**12. contradiction** - two values without an explicit change
- meridian › Components › Feature Toggle | Architecture = Flag definitions reached only through the flag store adapter :: Feature Toggle must not depend on Config Service directly; flag definitions reach it only through the flag store adapter.
- meridian › Components › Feature Toggle | Depends On = Config Service :: Feature Toggle reads its flag definitions from Config Service.

**13. contradiction** - two values without an explicit change
- meridian › Components › Bounce Handler | Logging = Hard bounces WARN, soft bounces INFO, no recipient address :: Bounce Handler logs hard bounces at WARN and soft bounces at INFO, always including the provider message id and never the recipient address.
- meridian › Components › Bounce Handler | Logging = Provider message ID only :: Bounce Handler logs each classified bounce with the provider message ID and never with the recipient address.

**14. contradiction** - two values without an explicit change
- meridian › Components › Price Engine | Command (Test) = bazel test //services/price-engine/... :: The Price Engine test suite runs with bazel test //services/price-engine/... from the monorepo root.
- meridian › Components › Price Engine | Command (Test) = pytest -q services/price-engine/tests :: Price Engine tests run with pytest -q services/price-engine/tests from the repository root.

**15. contradiction** - two values without an explicit change
- meridian › Components › Config Service | Runtime = Go 1.23 :: The Config Service builds and runs on Go 1.23 in every environment.
- meridian › Components › Config Service | Runtime = Python 3.13 :: Config Service runs on Python 3.13 in both its production containers and its CI images.

**16. contradiction** - two values without an explicit change
- meridian › Components › Mail Composer | Naming (Files) = kebab-case with .mjml.ts suffix :: Mail Composer template source files are named in kebab-case with a .mjml.ts suffix.
- meridian › Components › Mail Composer | Naming (Files) = snake_case named by message type :: Mail Composer template modules are named in snake_case after their message type, for example order_shipped.py.

**17. contradiction** - two values without an explicit change
- meridian › Components › Tax Calculator | Naming (Tests) = test_<unit>_<condition>_<expected> :: Tax Calculator test names follow the pattern test_<unit>_<condition>_<expected>, for example test_rate_lookup_missing_region_raises.
- meridian › Components › Tax Calculator | Naming (Tests) = test_ prefix describing the rule :: Tax Calculator test function names start with test_ and state the rule under test, such as test_half_even_rounds_at_half_cent.

**18. contradiction** - two values without an explicit change
- meridian › Components › Config Service | Location = platform/config-service :: Config Service lives in the platform/config-service repository on the internal Git host.
- meridian › Components › Config Service | Location = services/config-service :: Config Service lives in the services/config-service directory of the Meridian monorepo.

**19. contradiction** - two values without an explicit change
- meridian › Components › Order Composer | Typing = frozen dataclasses :: Order Composer prefers frozen dataclasses for order snapshots over plain dictionaries.
- meridian › Components › Order Composer | Typing = strict type checking :: Every function in Order Composer that builds an order payload must declare its return type, and strict type checking must pass before merge.

**20. contradiction** - two values without an explicit change
- meridian › Components › Push Dispatcher | Command (Test) = make test-push :: Push Dispatcher unit tests run with make test-push, which skips the broker integration suite.
- meridian › Components › Push Dispatcher | Command (Test) = pytest tests/dispatcher -q :: The dispatcher test suite runs with pytest tests/dispatcher -q from the repository root.

**21. contradiction** - two values without an explicit change
- meridian › Components › Permission Engine | Purpose = Authorization decisions :: Permission Engine decides whether a principal may perform an action on a resource by evaluating stored policies.
- meridian › Components › Permission Engine | Purpose = Evaluate authorization policies :: Permission Engine evaluates authorization policies for every request that reaches a Meridian service.

**22. contradiction** - two values without an explicit change
- meridian › Components › Returns Desk | Coverage = 85 :: Returns Desk requires at least 85 percent test coverage on its main branch.
- meridian › Components › Returns Desk | Coverage = 80 :: Returns Desk requires at least 80 percent line coverage before a change can be merged.

**23. contradiction** - two values without an explicit change
- meridian › Components › Fraud Scoring | Typing = Strict mypy, public functions annotated :: Fraud Scoring requires type annotations on all public functions and runs mypy in strict mode in CI.
- meridian › Components › Fraud Scoring | Typing = Full annotations with mypy :: Every public function in Fraud Scoring carries full type annotations, and mypy checks them in CI.

**24. contradiction** - two values without an explicit change
- meridian › Team › Tomasz Kowal | Role = Warehouse integrations :: Tomasz Kowal is the Logistics engineer for warehouse integrations and supplier EDI.
- meridian › Team › Tomasz Kowal | Role = Backend engineer, carrier integrations :: Tomasz Kowal is a backend engineer who specialises in carrier integrations.

**25. contradiction** - two values without an explicit change
- meridian › Components › Shipment Tracker | Language = Python :: Shipment Tracker is written in Python and lives in the logistics monorepo under services/shipment_tracker.
- meridian › Components › Shipment Tracker | Location = services/shipment-tracker :: Shipment Tracker lives in the services/shipment-tracker directory of the logistics monorepo.

**26. contradiction** - two values without an explicit change
- meridian › Work › Rotate Redis credentials | Deadline = 2027-01-31 :: Rotate Redis credentials must be finished by 2027-01-31 to meet the quarterly audit.
- meridian › Work › Rotate Redis credentials | Deadline = 2026-12-15 :: The Redis credentials rotation task must be finished by 2026-12-15 so the old credentials expire before the holiday peak.

**27. contradiction** - two values without an explicit change
- meridian › Components › Secrets Broker | Error Handling = Never include secret values in errors :: Secrets Broker errors carry the secret path and a reason code, and never include the secret value itself.
- meridian › Components › Secrets Broker | Error Handling = Raise SecretNotFound :: Secrets Broker raises SecretNotFound when a requested secret path does not exist, and never returns None to signal absence.

**28. contradiction** - two values without an explicit change
- meridian › Components › Export Job | Error Handling = Retry chunk three times, then fail the job :: Export Job retries a failed chunk three times with exponential backoff and marks the whole job failed if the last retry also fails.
- meridian › Components › Export Job | Error Handling = Exit non-zero on failed file write :: Export Job exits with a non-zero status on any failed file write instead of logging the error and continuing.

**29. contradiction** - two values without an explicit change
- meridian › Components › Price Engine | Logging = Log rule IDs and SKUs only :: Price Engine logs rule IDs and SKUs but never customer identifiers.
- meridian › Components › Price Engine | Logging = INFO batch IDs only :: Price Engine logs recalculation batch IDs at INFO level and never logs individual SKU prices.

**30. contradiction** - two values without an explicit change
- meridian › Decisions › ADR-16 Idempotent import runs | Decision = Bounce Handler is the only writer :: Only Bounce Handler may write to the Suppression List, and all other components must read it.
- meridian › Decisions › ADR-16 Idempotent import runs | Decision = Single writer :: Suppression updates are written only by the elected leader instance of the Suppression List service.
