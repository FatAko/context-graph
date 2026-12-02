-- The layout of graph.db as ContextGraph 1.0 created it (schema version 1, no version stamp).
-- Frozen: migration tests start from files of this shape. Never edit it; a later layout gets its own file
-- only if a test has to start from that version.
CREATE TABLE IF NOT EXISTS node(
  rowid INTEGER PRIMARY KEY,
  id TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  key TEXT NOT NULL,
  type TEXT NOT NULL,
  parent INTEGER REFERENCES node(rowid),
  description TEXT NOT NULL DEFAULT '',
  scaffold INTEGER NOT NULL DEFAULT 0,
  unassigned INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS node_parent ON node(parent);

CREATE TABLE IF NOT EXISTS alias(
  key TEXT NOT NULL,
  node INTEGER NOT NULL REFERENCES node(rowid),
  alias TEXT NOT NULL,
  PRIMARY KEY(key, node)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS statement(
  id INTEGER PRIMARY KEY,
  node INTEGER NOT NULL REFERENCES node(rowid),
  aspect TEXT NOT NULL,
  aspect_key TEXT NOT NULL,
  view TEXT NOT NULL DEFAULT '',
  view_key TEXT NOT NULL DEFAULT '',
  value TEXT NOT NULL,
  value_key TEXT NOT NULL,
  text TEXT NOT NULL,
  kind TEXT NOT NULL,
  modality TEXT NOT NULL,
  activity TEXT NOT NULL,
  polarity TEXT NOT NULL DEFAULT '+',
  revision INTEGER NOT NULL DEFAULT 0,
  cardinality TEXT NOT NULL,
  free_aspect INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'active',
  replaced_by INTEGER,
  source TEXT NOT NULL,
  author TEXT NOT NULL DEFAULT '',
  session TEXT NOT NULL DEFAULT '',
  document TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  vector BLOB
);
CREATE INDEX IF NOT EXISTS statement_slot ON statement(node, aspect_key, view_key, status);
CREATE INDEX IF NOT EXISTS statement_status ON statement(status);

CREATE VIRTUAL TABLE IF NOT EXISTS statement_fts
  USING fts5(text, context, tokenize="unicode61 remove_diacritics 0");
CREATE VIRTUAL TABLE IF NOT EXISTS statement_vocab USING fts5vocab(statement_fts, 'row');

CREATE TABLE IF NOT EXISTS edge(
  id INTEGER PRIMARY KEY,
  source INTEGER NOT NULL REFERENCES node(rowid),
  type TEXT NOT NULL,
  target INTEGER NOT NULL REFERENCES node(rowid),
  statement INTEGER NOT NULL,
  active INTEGER NOT NULL DEFAULT 1,
  UNIQUE(source, type, target, statement)
);
CREATE INDEX IF NOT EXISTS edge_source ON edge(source, active);
CREATE INDEX IF NOT EXISTS edge_target ON edge(target, active);
CREATE INDEX IF NOT EXISTS edge_statement ON edge(statement);

CREATE TABLE IF NOT EXISTS document(
  rowid INTEGER PRIMARY KEY,
  key TEXT NOT NULL UNIQUE,
  title TEXT NOT NULL,
  node INTEGER REFERENCES node(rowid),
  text TEXT NOT NULL,
  digest TEXT NOT NULL,
  version INTEGER NOT NULL DEFAULT 1,
  author TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS document_node ON document(node);

CREATE TABLE IF NOT EXISTS document_version(
  document INTEGER NOT NULL REFERENCES document(rowid),
  version INTEGER NOT NULL,
  title TEXT NOT NULL,
  text TEXT NOT NULL,
  digest TEXT NOT NULL,
  author TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  PRIMARY KEY(document, version)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS section(
  id INTEGER PRIMARY KEY,
  document INTEGER NOT NULL REFERENCES document(rowid),
  idx INTEGER NOT NULL,
  heading TEXT NOT NULL,
  text TEXT NOT NULL,
  vector BLOB
);
CREATE INDEX IF NOT EXISTS section_document ON section(document);

CREATE VIRTUAL TABLE IF NOT EXISTS section_fts
  USING fts5(text, context, tokenize="unicode61 remove_diacritics 0");

CREATE TABLE IF NOT EXISTS conflict(
  id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open',
  note TEXT NOT NULL DEFAULT '',
  winner INTEGER,
  created_at REAL NOT NULL,
  resolved_at REAL
);
CREATE TABLE IF NOT EXISTS conflict_statement(
  conflict INTEGER NOT NULL REFERENCES conflict(id),
  statement INTEGER NOT NULL,
  PRIMARY KEY(conflict, statement)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS conflict_statement_statement ON conflict_statement(statement);

CREATE TABLE IF NOT EXISTS check_queue(statement INTEGER PRIMARY KEY, queued_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS checked_pair(
  a INTEGER NOT NULL,
  b INTEGER NOT NULL,
  verdict TEXT NOT NULL,
  PRIMARY KEY(a, b)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS journal(id INTEGER PRIMARY KEY, at REAL NOT NULL, kind TEXT NOT NULL, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
