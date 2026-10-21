-- Detection events schema for Oracle AI Database 26ai. Run as your workshop user (default YOLO26).
-- {{DIM}} is the embedding size of your YOLO model (256 for the yolo26 detect family used here).
-- Comments on tables and columns are not decoration: Select AI sends them to the language model.

create table detection_runs (
  run_id         number generated always as identity primary key,
  model_name     varchar2(200) not null,
  source_name    varchar2(500),
  conf_threshold number(4,3),
  started_at     timestamp with time zone default systimestamp not null
);

create table frames (
  frame_id    number generated always as identity primary key,
  run_id      number not null references detection_runs (run_id) on delete cascade,
  source_name varchar2(500) not null,
  frame_no    number not null,
  captured_at timestamp with time zone not null,
  frame_file  varchar2(1000),
  width       number,
  height      number,
  embedding   vector({{DIM}}, float32)
);

create table detections (
  detection_id number generated always as identity primary key,
  frame_id     number not null references frames (frame_id) on delete cascade,
  class_name   varchar2(64) not null,
  confidence   number(5,4) not null check (confidence between 0 and 1),
  x1 number(8,1), y1 number(8,1), x2 number(8,1), y2 number(8,1)
);

create index detections_frame_ix on detections (frame_id);
create index detections_class_ix on detections (class_name);

comment on table detection_runs is 'One row per execution of the detector over a video, webcam session or image folder';
comment on table frames is 'One row per processed video frame or image, with an embedding vector of the frame';
comment on table detections is 'One row per object found by the model in a frame (bounding box in pixels, class and confidence 0-1)';
comment on column detections.class_name is 'Detected class: mask = person wearing a face mask, no_mask = person without a face mask';
comment on column detections.confidence is 'Model confidence between 0 and 1; below 0.5 means the model is unsure';
comment on column frames.captured_at is 'Time the frame was processed (UTC offset included)';
comment on column frames.embedding is 'Float32 feature vector of the frame produced by the YOLO model, used for similarity search';

create or replace view detection_events as
select d.detection_id, r.run_id, r.model_name, f.frame_id, f.source_name, f.frame_no, f.captured_at,
       d.class_name, d.confidence, d.x1, d.y1, d.x2, d.y2
  from detections d
  join frames f on f.frame_id = d.frame_id
  join detection_runs r on r.run_id = f.run_id;

create or replace view frame_compliance as
select f.frame_id, f.run_id, f.source_name, f.frame_no, f.captured_at,
       count(case when d.class_name = 'mask' then 1 end)    as mask_count,
       count(case when d.class_name = 'no_mask' then 1 end) as no_mask_count,
       count(d.detection_id)                                 as people_count,
       case when count(d.detection_id) = 0 then null
            else round(100 * count(case when d.class_name = 'mask' then 1 end) / count(d.detection_id), 1)
       end as compliance_pct
  from frames f
  left join detections d on d.frame_id = f.frame_id
 group by f.frame_id, f.run_id, f.source_name, f.frame_no, f.captured_at;

comment on table detection_events is 'Flat view of every detection with its run, source file and frame time';
comment on table frame_compliance is 'Per frame: number of people with a mask, without a mask, and the mask compliance percentage (null when nobody was detected)';
