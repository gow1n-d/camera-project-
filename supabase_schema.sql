-- Run once in Supabase Dashboard -> SQL Editor
-- Stores uploaded target image metadata + matched evidence image metadata.

create table if not exists public.recognition_records (
    id uuid primary key default gen_random_uuid(),
    session_id text not null,
    status text not null default 'scanning' check (status in ('scanning', 'matched', 'reset')),
    uploaded_filename text not null,
    uploaded_storage_path text,
    reference_images jsonb not null default '[]'::jsonb,
    evidence_filename text,
    evidence_storage_path text,
    evidence_camera text,
    match_score double precision,
    detected_faces integer default 0,
    mode text default 'balanced',
    created_at timestamptz not null default now(),
    matched_at timestamptz
);

create index if not exists idx_recognition_records_created_at
    on public.recognition_records (created_at desc);

-- Keep biometric records private: backend uses SUPABASE_SECRET_KEY (bypasses RLS).
alter table public.recognition_records enable row level security;
