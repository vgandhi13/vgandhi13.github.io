-- Collection keys are defined in private settings, not in public schema files.
-- The database only checks their format.
alter table public.collection_entries
  drop constraint collection_entries_collection_check,
  add constraint collection_entries_collection_check
    check (collection ~ '^[A-Za-z][A-Za-z0-9-]*$');
