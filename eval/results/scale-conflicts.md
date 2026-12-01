# Scale test: open conflicts for human review

A random sample of the conflicts that were open at the end. Judge whether each one is a real
contradiction that a human should decide.

**1. contradiction** - two values without an explicit change
- meridian › Components › Device Registry | Database = PostgreSQL 16 :: Device Registry stores device records in PostgreSQL 16 with device_id as the primary key.
- meridian › Components › Device Registry | Database = SQLite :: Device Registry currently stores its records in a local SQLite file until the Postgres migration lands.

**2. contradiction** - two values without an explicit change
- meridian › Components › Tax Calculator | Logging = structured JSON with jurisdiction and rate version :: Tax Calculator logs are emitted as structured JSON and every calculation entry includes the jurisdiction code and the rate table version.
- meridian › Components › Tax Calculator | Logging = rate table version at debug level :: Tax Calculator logs the rate table version on each calculation at debug level and never logs monetary amounts.

**3. contradiction** - two values without an explicit change
- meridian › Components › Tax Calculator | Formatter = ruff format, line length 100 :: Tax Calculator code is formatted with ruff format using a line length of 100.
- meridian › Components › Tax Calculator | Formatter = ruff format :: Tax Calculator code is formatted with `ruff format` using default settings.

**4. contradiction** - two values without an explicit change
- meridian › Components › Push Dispatcher | Logging = One structured line per delivery attempt :: Push Dispatcher logs one structured line per delivery attempt containing a hash of the device token, never the raw token.
- meridian › Components › Push Dispatcher | Logging = Log token suffix only :: Push Dispatcher logs only the last four characters of a device token, so that full push identifiers never reach log storage.

**5. contradiction** - two values without an explicit change
- meridian › Components › Label Printer | Logging = Printer serial in every job log :: Label Printer logs the printer serial number with every print job so that jobs can be traced to a device.
- meridian › Components › Label Printer | Logging = INFO per print job with shipment and printer IDs :: Label Printer logs each print job at INFO level with the shipment ID and the printer ID.

**6. contradiction** - two values without an explicit change
- meridian › Components › Bounce Handler | Logging = Hard bounces WARN, soft bounces INFO, no recipient address :: Bounce Handler logs hard bounces at WARN and soft bounces at INFO, always including the provider message id and never the recipient address.
- meridian › Components › Bounce Handler | Logging = Provider message ID only :: Bounce Handler logs each classified bounce with the provider message ID and never with the recipient address.

**7. contradiction** - two values without an explicit change
- meridian › Components › Product Importer | Naming (Files) = snake_case named after supplier format :: Product Importer parser modules are snake_case and named after the supplier format they handle, for example supplier_csv.py.
- meridian › Components › Product Importer | Naming (Files) = snake_case named after the feed format :: Product Importer modules are snake_case and named after the feed format they parse, such as csv_feed.py or edi_feed.py.

**8. contradiction** - two values without an explicit change
- meridian | Release Process = tagged releases from main only :: Production deployments are made only from tagged releases cut from main.
- meridian | Release Process = Hotfix from main :: Hotfixes for messaging services are branched from the production tag, merged to main after deployment, and never released directly from a feature branch.

**9. contradiction** - two values without an explicit change
- meridian › Components › Feature Toggle | Command (Test) = make test-flags :: Run the Feature Toggle test suite with make test-flags.
- meridian › Components › Feature Toggle | Command (Test) = make test :: The Feature Toggle test suite is run with `make test` from the repository root.

**10. contradiction** - two values without an explicit change
- meridian › Components › Session Store | Configuration = SESSION_IDLE_TIMEOUT :: The SESSION_IDLE_TIMEOUT environment variable sets the idle session expiry in seconds and defaults to 1800.
- meridian › Components › Session Store | Configuration = SESSION_IDLE_TIMEOUT_SECONDS :: The environment variable SESSION_IDLE_TIMEOUT_SECONDS sets the idle timeout for sessions and defaults to 1800.

**11. contradiction** - two values without an explicit change
- meridian › Tools › PostgreSQL | Purpose = primary relational store for orders :: PostgreSQL is the primary relational store for orders and is used by Order Composer for durable order records.
- meridian › Tools › PostgreSQL | Purpose = Relational store for rollups and funnel state :: PostgreSQL is the relational store for Metric Rollup outputs and Funnel Explorer state.
- meridian › Tools › PostgreSQL | Purpose = Rollup and event storage :: PostgreSQL stores the raw event tables and the rollup tables that the analytics components read.

**12. contradiction** - two values without an explicit change
- meridian › Components › Feature Toggle | Architecture = Flag definitions reached only through the flag store adapter :: Feature Toggle must not depend on Config Service directly; flag definitions reach it only through the flag store adapter.
- meridian › Components › Feature Toggle | Depends On = Config Service :: Feature Toggle reads its flag definitions from Config Service.

**13. contradiction** - two values without an explicit change
- meridian › Work › Quiet Hours | Purpose = Suppress non-transactional sends at night :: Quiet Hours suppresses non-transactional sends during the recipient's local night window.
- meridian › Work › Quiet Hours | Purpose = Hold non-urgent messages during a recipient's configured quiet period. :: Quiet Hours exists to hold non-urgent messages while a recipient is inside their configured quiet period.

**14. contradiction** - two values without an explicit change
- meridian › Components › Price Engine | Command (Test) = bazel test //services/price-engine/... :: The Price Engine test suite runs with bazel test //services/price-engine/... from the monorepo root.
- meridian › Components › Price Engine | Command (Test) = pytest -q services/price-engine/tests :: Price Engine tests run with pytest -q services/price-engine/tests from the repository root.

**15. contradiction** - two values without an explicit change
- meridian › Components › Job Runner | Command (Test) = go test ./... :: The Job Runner test suite is run with the command go test ./... from the repository root.
- meridian › Components › Job Runner | Command (Test) = make test-unit :: Job Runner unit tests run with make test-unit, while the database-backed suite runs separately with make test-integration.

**16. contradiction** - two values without an explicit change
- meridian › Components › Mail Composer | Naming (Functions) = snake_case with a leading verb :: Mail Composer functions are named in snake_case and begin with a verb such as build_, render_ or send_.
- meridian › Components › Mail Composer | Naming (Functions) = snake_case verb-first :: Mail Composer functions are named in snake_case and start with a verb, such as build_preview_html or render_plain_text.

**17. contradiction** - two values without an explicit change
- meridian › Components › Refund Service | Owner = Elif Yildiz :: Elif Yildiz is the owner of the Refund Service and is the first contact for refund incidents.
- meridian › Components › Refund Service | Owner = Mert Demir :: Mert Demir is the owner of the Refund Service component and signs off on changes to refund idempotency handling.

**18. contradiction** - two values without an explicit change
- meridian › Components › Carrier Adapter | Configuration = CARRIER_API_TIMEOUT_SECONDS :: The environment variable CARRIER_API_TIMEOUT_SECONDS sets the per-request timeout for carrier calls and defaults to 10 seconds.
- meridian › Components › Carrier Adapter | Configuration = CARRIER_HTTP_TIMEOUT_MS :: The CARRIER_HTTP_TIMEOUT_MS environment variable sets the per-request timeout for carrier calls, and its default is 8000 milliseconds.

**19. contradiction** - two values without an explicit change
- meridian › Components › Order Composer | Logging = structlog with order_id :: Order Composer logs through structlog and attaches order_id to every log record it emits.
- meridian › Components › Order Composer | Logging = structured JSON logs with order_id :: Order Composer emits structured JSON logs and includes order_id in every log line that concerns an order.

**20. contradiction** - two values without an explicit change
- meridian › Components › Push Dispatcher › Retry Queue | Purpose = Retry failed push deliveries :: Retry Queue holds failed push deliveries and re-sends them with exponential backoff for up to five attempts.
- meridian › Components › Push Dispatcher › Retry Queue | Purpose = retry failed pushes :: Retry Queue holds failed push deliveries and re-sends them with exponential backoff.

**21. contradiction** - two values without an explicit change
- meridian › Components › Login Service | Owner = Kofi Mensah :: Kofi Mensah is the owner responsible for the Login Service and its on-call escalations.
- meridian › Components › Login Service | Owner = Ama Osei :: Ama Osei is the owner of the Login Service.

**22. contradiction** - two values without an explicit change
- meridian › Components › Returns Desk | Coverage = 85 :: Returns Desk requires at least 85 percent test coverage on its main branch.
- meridian › Components › Returns Desk | Coverage = 80 :: Returns Desk requires at least 80 percent line coverage before a change can be merged.

**23. contradiction** - two values without an explicit change
- meridian › Components › Card Gateway | Error Handling = GatewayTimeoutError :: The Card Gateway raises GatewayTimeoutError for upstream timeouts and never maps a timeout to a card decline code.
- meridian › Components › Card Gateway | Error Handling = GatewayError subclasses :: Card Gateway raises subclasses of GatewayError for upstream failures and never lets raw HTTP exceptions reach its callers.

**24. contradiction** - two values without an explicit change
- meridian › Components › Price Engine | Preferred Library = decimal :: Use decimal.Decimal for all monetary arithmetic in the Price Engine and never use float.
- meridian › Components › Price Engine | Preferred Library = java.math.BigDecimal for money arithmetic :: Use java.math.BigDecimal for all money arithmetic in Price Engine.

**25. contradiction** - two values without an explicit change
- meridian › Components › Product Importer | Configuration = IMPORTER_BATCH_SIZE :: The environment variable IMPORTER_BATCH_SIZE sets how many product rows are committed per transaction and defaults to 500.
- meridian › Components › Product Importer | Configuration = IMPORT_CHUNK_SIZE :: The IMPORT_CHUNK_SIZE environment variable sets how many CSV rows Product Importer commits per transaction, with a default of 1000.

**26. contradiction** - two values without an explicit change
- meridian › Components › Refund Service | Logging = no card token :: The Refund Service logs refund IDs and amounts in minor currency units but never logs card tokens.
- meridian › Components › Refund Service | Logging = One structured log line per refund state transition, tagged with the refund id :: Refund Service emits one structured log line for every refund state transition, tagged with the refund id.

**27. contradiction** - two values without an explicit change
- meridian › Components › Product Importer | Error Handling = ImportFeedError marks the job failed :: Feed parse failures raise ImportFeedError and mark the import job as failed instead of skipping rows silently.
- meridian › Components › Product Importer | Error Handling = Collect row errors :: Product Importer collects row-level validation failures into the import report and never raises for them, so one bad row does not abort the whole file.

**28. contradiction** - two values without an explicit change
- meridian › Components › Event Collector | Error Handling = Reject malformed events with 422 :: Event Collector responds to malformed event payloads with HTTP 422 and a machine-readable error code instead of silently dropping them.
- meridian › Components › Event Collector | Error Handling = Raise EnvelopeValidationError, never drop silently :: Event Collector raises EnvelopeValidationError for events that fail schema checks and never drops them silently.

**29. contradiction** - two values without an explicit change
- meridian › Components › Price Engine | Logging = Log rule IDs and SKUs only :: Price Engine logs rule IDs and SKUs but never customer identifiers.
- meridian › Components › Price Engine | Logging = INFO batch IDs only :: Price Engine logs recalculation batch IDs at INFO level and never logs individual SKU prices.

**30. contradiction** - two values without an explicit change
- meridian › Glossary › Settlement Window | Definition = weekly batch close :: Settlement Window is the weekly interval when payment batches close and prices must not change.
- meridian › Glossary › Settlement Window | Definition = Daily cutoff for acquirer batches :: A Settlement Window is the daily cutoff after which captured card payments are batched and sent to acquirers for settlement.
- meridian › Glossary › Settlement Window | Definition = time between authorization and capture :: A settlement window is the time between a payment authorization and its capture, during which an authorization hold can still be released.
