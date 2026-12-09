-- The applied version replaced the fixed list of collection keys to add one key.
-- The list was removed from this file; 20261209204825 replaced it with a format check.
alter table public.collection_entries
  drop constraint collection_entries_collection_check,
  add constraint collection_entries_collection_check
    check (collection ~ '^[A-Za-z][A-Za-z0-9-]*$');
