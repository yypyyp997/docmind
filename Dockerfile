# ===== 基础镜像：与本地开发一致的 Python 3.11 =====
FROM python:3.11-slim

WORKDIR /app

# 不缓冲 stdout：日志实时进 docker logs，不被 Python 攒着不吐
ENV PYTHONUNBUFFERED=1

# ===== 先只复制依赖清单再安装：利用层缓存 =====
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
RUN pip install --no-cache-dir sentence-transformers -i https://pypi.tuna.tsinghua.edu.cn/simple
# ===== 复制项目代码（.dockerignore 在这里生效）=====
COPY . .

EXPOSE 8000

# 批次二十六：--proxy-headers 信任反代转发头——Caddy 终结 TLS（传输层安全）后以
# http 转发进来，uvicorn 默认不信任 X-Forwarded-Proto（转发协议头，且默认只信
# 127.0.0.1 来源），StaticFiles 目录重定向（/app → /app/）会把 Location 拼成
# http://，浏览器跳回 http 撞 TLS 端口报错；compose 内网全部可信来源，取 *。
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
