-- Run this once in your Supabase Project -> SQL Editor -> New Query

create table if not exists public.student_states (
  student_id text primary key,
  profile_json jsonb not null,
  engine_history jsonb not null default '[]'::jsonb,
  total_xp integer not null default 0,
  current_level integer not null default 1,
  bottleneck_concept_id integer,
  updated_at timestamptz not null default now()
);

-- Index for fast sorting by recent activity in analytics/demo views
create index if not exists idx_student_states_updated_at
  on public.student_states (updated_at desc);
