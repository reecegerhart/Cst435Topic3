-- 002_see_sense_schema.sql
-- Reconciles the repo with the schema the code actually uses (runs, predictions,
-- image_metadata) and adds what the Topic 3 rubric needs: ablation metadata on
-- `runs`, plus SQL views that source the headline numbers, the per-technique
-- contribution, and the class-distribution histogram.
--
-- Safe to run on your live Supabase project AND on a fresh one (after 001).
-- Every statement is idempotent. Apply: SQL Editor -> New query -> paste -> Run.
--
-- Privacy invariant (unchanged): raw pixels are never stored. Only a SHA-256
-- hash, dimensions, predicted label and top-5 probabilities are persisted.

-- ---------------------------------------------------------------------------
-- runs: one row per training run (headline AND ablation runs).
-- ---------------------------------------------------------------------------
create table if not exists runs (
    id           bigint generated always as identity primary key,
    created_at   timestamptz not null default now()
);

alter table runs add column if not exists name          text;
alter table runs add column if not exists model_type    text;
alter table runs add column if not exists dataset       text;
alter table runs add column if not exists epochs        integer;
alter table runs add column if not exists batch_size    integer;
alter table runs add column if not exists lr            double precision;
alter table runs add column if not exists weight_decay  double precision default 0;
alter table runs add column if not exists seed          integer;
alter table runs add column if not exists hyperparams   jsonb default '{}'::jsonb;
alter table runs add column if not exists train_loss    double precision;
alter table runs add column if not exists train_acc     double precision;
alter table runs add column if not exists val_loss      double precision;
alter table runs add column if not exists val_acc       double precision;
alter table runs add column if not exists test_loss     double precision;
alter table runs add column if not exists test_acc      double precision;
alter table runs add column if not exists history       jsonb;
alter table runs add column if not exists gallery       jsonb;
alter table runs add column if not exists weights_uri   text;

-- New for the ablation study. Existing rows (your baseline + improved) become
-- experiment = 'headline' automatically.
--   experiment    'headline' | 'ablation'
--   ablation_mode 'add'  = baseline + ONE technique
--                 'drop' = improved minus ONE technique
--   technique     augmentation | batch_norm | dropout | weight_decay | cosine_schedule
alter table runs add column if not exists experiment    text not null default 'headline';
alter table runs add column if not exists ablation_mode text;
alter table runs add column if not exists technique     text;

-- 001_init.sql created runs with legacy NOT NULL columns the API no longer
-- writes. Relax them if they are still present (no-op on an already-migrated DB).
do $$
declare col text;
begin
    foreach col in array array['dataset_id', 'accuracy', 'macro_f1', 'lr', 'batch_size', 'epochs']
    loop
        if exists (select 1 from information_schema.columns
                   where table_schema = 'public' and table_name = 'runs'
                     and column_name = col and is_nullable = 'NO') then
            execute format('alter table runs alter column %I drop not null', col);
        end if;
    end loop;
end $$;

do $$
begin
    if not exists (select 1 from pg_constraint where conname = 'runs_experiment_check') then
        alter table runs add constraint runs_experiment_check
            check (experiment in ('headline', 'ablation'));
    end if;
end $$;

create index if not exists idx_runs_created_at on runs (created_at desc);
create index if not exists idx_runs_experiment on runs (experiment, model_type);

-- ---------------------------------------------------------------------------
-- predictions: one row per served prediction (hash + label + top-5 only).
-- ---------------------------------------------------------------------------
create table if not exists predictions (
    id               bigint generated always as identity primary key,
    image_hash       text    not null,
    predicted_label  integer not null,
    predicted_class  text    not null,
    top5             jsonb   not null,
    served_by_run_id bigint  not null references runs (id) on delete cascade,
    created_at       timestamptz not null default now()
);

create index if not exists idx_predictions_run_id     on predictions (served_by_run_id);
create index if not exists idx_predictions_created_at on predictions (created_at desc);

-- ---------------------------------------------------------------------------
-- image_metadata: dimensions of each upload, linked 1:1 to a prediction.
-- ---------------------------------------------------------------------------
create table if not exists image_metadata (
    id            bigint generated always as identity primary key,
    prediction_id bigint  not null references predictions (id) on delete cascade,
    image_hash    text    not null,
    width         integer not null,
    height        integer not null,
    channels      integer not null,
    label         text    not null,
    created_at    timestamptz not null default now()
);

create index if not exists idx_image_metadata_prediction_id on image_metadata (prediction_id);

-- ---------------------------------------------------------------------------
-- Row Level Security. The Streamlit app reads runs and predictions with the
-- ANON key; the API writes with the SERVICE-ROLE key (bypasses RLS). Nothing
-- else is anon-readable.
-- ---------------------------------------------------------------------------
alter table runs           enable row level security;
alter table predictions    enable row level security;
alter table image_metadata enable row level security;

drop policy if exists "anon can read runs" on runs;
create policy "anon can read runs" on runs for select to anon using (true);

drop policy if exists "anon can read predictions" on predictions;
create policy "anon can read predictions" on predictions for select to anon using (true);

-- ---------------------------------------------------------------------------
-- Views (security_invoker, so they obey the RLS policies above).
-- ---------------------------------------------------------------------------

-- Headline numbers: newest baseline and newest improved run.
create or replace view run_headline with (security_invoker = true) as
select distinct on (model_type)
       model_type, id as run_id, name, seed, epochs, batch_size, lr, weight_decay,
       train_acc, val_acc, test_acc, test_loss, created_at
from runs
where experiment = 'headline' and model_type in ('baseline', 'improved')
order by model_type, created_at desc;

-- Per-technique contribution, in accuracy points on the 10,000-image test set.
--   add  : (baseline + technique)  minus  baseline      -> what it adds alone
--   drop : improved  minus  (improved - technique)      -> what removing it costs
-- Uses the newest run of each (mode, technique) pair.
create or replace view technique_contribution with (security_invoker = true) as
with base as (select test_acc from run_headline where model_type = 'baseline'),
     imp  as (select test_acc from run_headline where model_type = 'improved'),
     latest as (
         select distinct on (ablation_mode, technique)
                id, name, ablation_mode, technique, seed, epochs, test_acc, test_loss, created_at
         from runs
         where experiment = 'ablation'
         order by ablation_mode, technique, created_at desc
     )
select l.technique,
       l.ablation_mode,
       l.name,
       l.id        as run_id,
       l.test_acc,
       l.test_loss,
       round(((case when l.ablation_mode = 'add'
                    then l.test_acc - base.test_acc
                    else imp.test_acc - l.test_acc end) * 100)::numeric, 2) as contribution_pts
from latest l, base, imp;

-- Histogram of what visitors have classified (no images, just class counts).
create or replace view class_distribution with (security_invoker = true) as
select predicted_class, count(*)::int as n
from predictions
group by predicted_class
order by n desc;

grant select on run_headline, technique_contribution, class_distribution to anon, authenticated;
