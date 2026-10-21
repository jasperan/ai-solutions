-- Run as ADMIN (Database Actions > SQL, "Run Script"). Removes everything the workshop created in the database:
-- the Select AI network access entry and the YOLO26 user with all its tables, views, credential and profile.
-- Skip the ACE part if you never ran select_ai_acl.sql (it is safe either way).
accept genai_region char prompt 'OCI Generative AI region used in Lab 9 (e.g. us-chicago-1), or press Enter to skip: '

begin
  if '&genai_region' is not null then
    dbms_network_acl_admin.remove_host_ace(
      host => 'inference.generativeai.&genai_region..oci.oraclecloud.com',
      ace  => xs$ace_type(privilege_list => xs$name_list('http'),
                          principal_name => 'YOLO26',
                          principal_type => xs_acl.ptype_db));
  end if;
exception when others then null;
end;
/

drop user yolo26 cascade;
