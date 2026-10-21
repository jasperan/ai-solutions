-- Run as ADMIN (Database Actions > SQL). Replace the password first; it must follow the database password rules.
create user yolo26 identified by "ChangeMe_Str0ng_Passw0rd#" quota unlimited on data;
grant db_developer_role to yolo26;
