-- Select AI step 2 of 2 - run as YOLO26 (Database Actions > SQL, "Run Script").
-- Creates a credential from your OCI Generative AI API key and a profile that may see only the detection objects.
-- Prompts for: region, chat model id (copy it from the OCI Generative AI model catalog), API key.
accept genai_region char prompt 'OCI Generative AI region (e.g. us-chicago-1): '
accept genai_model  char prompt 'Chat model id from the model catalog: '
accept genai_key    char prompt 'OCI Generative AI API key (sk-...): ' hide

begin
  begin dbms_cloud.drop_credential('GENAI_CRED'); exception when others then null; end;
  dbms_cloud.create_credential(credential_name => 'GENAI_CRED', username => 'OPENAI', password => '&genai_key');

  begin dbms_cloud_ai.drop_profile('YOLO_GENAI', force => true); exception when others then null; end;
  dbms_cloud_ai.create_profile(
    profile_name => 'YOLO_GENAI',
    attributes   => '{"provider": "openai",
                      "credential_name": "GENAI_CRED",
                      "provider_endpoint": "inference.generativeai.&genai_region..oci.oraclecloud.com",
                      "model": "&genai_model",
                      "object_list": [{"owner": "YOLO26", "name": "DETECTION_EVENTS"},
                                      {"owner": "YOLO26", "name": "FRAME_COMPLIANCE"},
                                      {"owner": "YOLO26", "name": "DETECTION_RUNS"}]}');
end;
/

exec dbms_cloud_ai.set_profile('YOLO_GENAI')

-- The generated SQL (no execution) and the answer for a plain-English question:
select dbms_cloud_ai.generate(prompt => 'How many frames had at least one person without a mask?',
                              profile_name => 'YOLO_GENAI', action => 'showsql') as generated_sql from dual;

select dbms_cloud_ai.generate(prompt => 'How many frames had at least one person without a mask?',
                              profile_name => 'YOLO_GENAI', action => 'runsql') as answer from dual;

select ai how many boxes were detected per class and what is the average confidence;
select ai showsql which 5 frames have the lowest mask compliance percentage among frames where someone has no mask;
select ai narrate what is the average mask compliance percentage across frames that contain people;
