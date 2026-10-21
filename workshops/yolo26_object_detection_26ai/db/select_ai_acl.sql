-- Select AI step 1 of 2 - run as ADMIN in Autonomous AI Database (Database Actions > SQL, "Run Script").
-- Lets the workshop user call Select AI and reach the OCI Generative AI endpoint.
-- Prompts for the region of your endpoint, e.g. us-chicago-1.
accept genai_region char prompt 'OCI Generative AI region (e.g. us-chicago-1): '

grant execute on dbms_cloud_ai to yolo26;
grant execute on dbms_cloud to yolo26;

begin
  dbms_network_acl_admin.append_host_ace(
    host => 'inference.generativeai.&genai_region..oci.oraclecloud.com',
    ace  => xs$ace_type(privilege_list => xs$name_list('http'),
                        principal_name => 'YOLO26',
                        principal_type => xs_acl.ptype_db));
end;
/

select host, principal, privilege from dba_host_aces where principal = 'YOLO26';
