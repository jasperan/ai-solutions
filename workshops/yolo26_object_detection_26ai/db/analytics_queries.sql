-- Plain-SQL answers to the questions you will later ask Select AI in plain English.
-- Run: python db/run_sql.py db/analytics_queries.sql   (or paste into Database Actions > SQL)

-- show
select count(*) as runs from detection_runs;

-- show
select class_name, count(*) as boxes, round(avg(confidence), 3) as avg_confidence
  from detections group by class_name order by boxes desc;

-- show
select count(*) as frames_with_a_person_without_mask
  from frame_compliance where no_mask_count > 0;

-- show
select frame_no, no_mask_count, people_count, compliance_pct
  from frame_compliance where no_mask_count > 0
 order by compliance_pct, frame_no fetch first 5 rows only;

-- show
select class_name, count(*) as low_confidence_boxes
  from detections where confidence < 0.5 group by class_name;

-- show
select round(avg(compliance_pct), 1) as avg_compliance_pct, count(*) as frames_with_people
  from frame_compliance where people_count > 0;
