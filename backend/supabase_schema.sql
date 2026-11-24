-- ============================================================================
-- ShikshaTrace Normalized Production Database Schema (PostgreSQL / Supabase)
-- Run this once in Supabase -> SQL Editor -> New Query
--
-- Tables (3NF):
--   1. public.concepts             - 15 locked CBSE Class 10 micro-concepts
--   2. public.students             - Authenticated / guest student profiles & KPIs
--   3. public.student_mastery      - Normalized per-concept mastery (15 rows/student)
--   4. public.interaction_turns    - Full turn diagnostics (text/transcribed math only; no raw images)
--   5. public.glasskt_trajectories - Sequential verified steps for GlassKT inference
-- ============================================================================

-- 1. Reference table of the 15 CBSE Class 10 Math micro-concepts
create table if not exists public.concepts (
  concept_id integer primary key check (concept_id between 0 and 14),
  code text not null unique,
  chapter text not null,
  prerequisites integer[] not null default '{}'
);

insert into public.concepts (concept_id, code, chapter, prerequisites) values
  (0,  'QUAD_STD_FORM',          'Quadratic Equations',      '{}'),
  (1,  'QUAD_SIGN_RULES',        'Quadratic Equations',      '{0}'),
  (2,  'QUAD_FACTORIZATION',     'Quadratic Equations',      '{0,1}'),
  (3,  'QUAD_DISCRIMINANT',      'Quadratic Equations',      '{0,1}'),
  (4,  'QUAD_FORMULA',           'Quadratic Equations',      '{0,1,3}'),
  (5,  'AP_COMMON_DIFF',         'Arithmetic Progressions',  '{}'),
  (6,  'AP_NEG_FRAC_DIFF',       'Arithmetic Progressions',  '{5}'),
  (7,  'AP_NTH_TERM',            'Arithmetic Progressions',  '{5,6}'),
  (8,  'AP_FIND_N',              'Arithmetic Progressions',  '{6,7}'),
  (9,  'AP_SUM_FORMULA',         'Arithmetic Progressions',  '{7,8}'),
  (10, 'COORD_DISTANCE',         'Coordinate Geometry',      '{}'),
  (11, 'COORD_COLLINEARITY',     'Coordinate Geometry',      '{10}'),
  (12, 'COORD_SECTION_PAIRING',  'Coordinate Geometry',      '{10}'),
  (13, 'COORD_FIND_RATIO',       'Coordinate Geometry',      '{12}'),
  (14, 'COORD_MIDPOINT',         'Coordinate Geometry',      '{10,12}')
on conflict (concept_id) do nothing;

-- 2. Students table (OAuth identity + live session KPIs)
create table if not exists public.students (
  student_id text primary key,
  email text,
  display_name text,
  avatar_url text,
  auth_provider text not null default 'guest' check (auth_provider in ('google', 'guest')),
  total_xp integer not null default 0 check (total_xp >= 0),
  error_streak integer not null default 0 check (error_streak >= 0),
  current_level smallint not null default 1 check (current_level between 1 and 4),
  affect_state text not null default 'confident' check (affect_state in ('frustrated', 'confused', 'rushed', 'confident')),
  bottleneck_concept_id integer references public.concepts(concept_id) on delete set null,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_students_updated_at on public.students (updated_at desc);

-- 3. Per-student, per-concept mastery vector (normalized 15 rows per student)
create table if not exists public.student_mastery (
  student_id text not null references public.students(student_id) on delete cascade,
  concept_id integer not null references public.concepts(concept_id) on delete restrict,
  mastery_score double precision not null default 0.50 check (mastery_score >= 0.0 and mastery_score <= 1.0),
  updated_at timestamptz not null default now(),
  primary key (student_id, concept_id)
);

-- 4. Turn-by-turn diagnostic log (stores prompt / transcribed photo text only; never raw image bytes)
create table if not exists public.interaction_turns (
  id bigserial primary key,
  student_id text not null references public.students(student_id) on delete cascade,
  turn_timestamp timestamptz not null default now(),
  prompt_text text not null,
  input_mode text not null default 'text' check (input_mode in ('text', 'photo')),
  concept_id integer not null references public.concepts(concept_id) on delete restrict,
  is_step_correct smallint not null check (is_step_correct in (-1, 0, 1)),
  csi_score double precision not null check (csi_score >= 0.0 and csi_score <= 1.0),
  lis_score double precision not null check (lis_score >= 0.0 and lis_score <= 1.0),
  prompt_level smallint not null check (prompt_level between 1 and 4),
  xp_awarded integer not null check (xp_awarded >= 0),
  affect_state text not null check (affect_state in ('frustrated', 'confused', 'rushed', 'confident')),
  rl_action_type text not null,
  bottleneck_concept_id integer references public.concepts(concept_id) on delete set null
);

create index if not exists idx_interaction_turns_student_time
  on public.interaction_turns (student_id, turn_timestamp desc);

-- 5. GlassKT sequential verified interaction trajectory (last 50 steps per student)
create table if not exists public.glasskt_trajectories (
  id bigserial primary key,
  student_id text not null references public.students(student_id) on delete cascade,
  step_index integer not null check (step_index >= 0),
  concept_id integer not null references public.concepts(concept_id) on delete restrict,
  required_concept_ids integer[] not null default '{}',
  correct smallint not null check (correct in (0, 1)),
  difficulty double precision not null default 0.50,
  created_at timestamptz not null default now(),
  unique (student_id, step_index)
);

create index if not exists idx_glasskt_trajectories_student_step
  on public.glasskt_trajectories (student_id, step_index asc);
