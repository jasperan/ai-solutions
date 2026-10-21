-- Remove everything created by schema.sql (run before re-creating the tables with a different embedding size).
drop view frame_compliance;
drop view detection_events;
drop table detections purge;
drop table frames purge;
drop table detection_runs purge;
