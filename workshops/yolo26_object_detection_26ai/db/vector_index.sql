-- Optional: an approximate (IVF) vector index. With a few hundred frames exact search is already instant; use
-- an index when the FRAMES table grows to hundreds of thousands of rows. IVF needs no extra memory pool.
create vector index frames_embedding_ix on frames (embedding)
  organization neighbor partitions
  distance cosine
  with target accuracy 90;

-- show
select index_name, index_type, status from user_indexes where index_name = 'FRAMES_EMBEDDING_IX';

-- show
select f.frame_id, round(vector_distance(f.embedding, (select embedding from frames where frame_id = 1), cosine), 4) as dist
  from frames f where f.embedding is not null
 order by vector_distance(f.embedding, (select embedding from frames where frame_id = 1), cosine)
 fetch approximate first 3 rows only;
