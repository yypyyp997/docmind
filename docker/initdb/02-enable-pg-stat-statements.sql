-- 批次十六（ADR-012）：慢查询监控面——新环境首次初始化时自动装配 pg_stat_statements。
-- 注意：本脚本只在"空数据目录首次 initdb"时由 docker-entrypoint-initdb.d 执行；
-- 已有数据卷的存量环境不会重跑 initdb，请手动执行一次：
--   docker exec docmind-postgres-1 psql -U docmind -d docmind -c "CREATE EXTENSION IF NOT EXISTS pg_stat_statements;"
-- 前提：shared_preload_libraries 已含 pg_stat_statements（compose command 已装配），
-- 否则 CREATE EXTENSION 会报 "must be loaded via shared_preload_libraries"。
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
