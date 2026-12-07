# Custom OSWorld：从 Azure Blob 下载 OSWorld File Cache

本文说明如何配置 Custom OSWorld，使任务 setup 和 evaluator 中引用的 OSWorld 文件缓存从 Azure Blob mirror 下载，而不是直接访问 Hugging Face。

## 1. 适用范围

当前 URL rewrite 仅处理以下前缀：

```text
https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/resolve/main/
```

不匹配该前缀的 URL 会保持不变。如果没有设置 Azure Blob base URL，也会继续使用原始 Hugging Face URL。

## 2. Azure Blob 目录结构

Azure Blob mirror 必须保留 `resolve/main/` 之后的相对路径。

例如，原始 URL：

```text
https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/resolve/main/chrome/44ee5668-ecd5-4366-a6ce-c1c9b8d4e938/history_empty.sqlite?download=true
```

如果 Azure base URL 是：

```text
https://<account>.blob.core.windows.net/<container>/osworld_hf_file_cache
```

则对应文件必须位于：

```text
https://<account>.blob.core.windows.net/<container>/osworld_hf_file_cache/chrome/44ee5668-ecd5-4366-a6ce-c1c9b8d4e938/history_empty.sqlite
```

原始 URL 中的 `?download=true` 会被移除，并由 Azure SAS query string 替代。

## 3. 配置环境变量

启动 Custom OSWorld 前设置：

```bash
export OSWORLD_FILE_CACHE_AZURE_BASE_URL="https://<account>.blob.core.windows.net/<container>/osworld_hf_file_cache"
export OSWORLD_FILE_CACHE_AZURE_SAS_TOKEN="<sas-token>"
```

SAS token 可以带或不带开头的 `?`。兼容的旧变量名是：

```bash
export OSWORLD_FILE_CACHE_SAS_TOKEN="<sas-token>"
```

也可以把 SAS token 直接放入 base URL：

```bash
export OSWORLD_FILE_CACHE_AZURE_BASE_URL="https://<account>.blob.core.windows.net/<container>/osworld_hf_file_cache?<sas-token>"
```

建议优先将 base URL 和 SAS token 分开配置，便于轮换 token，并避免在日志中意外输出完整访问 URL。

启动评测的 Python 进程必须继承这些环境变量。若使用 `.env`，应从 Custom OSWorld 根目录启动，并确认入口程序已加载该文件。

## 4. URL rewrite 行为

核心实现位于：

```text
desktop_env/utils/file_cache_mirror.py
```

`rewrite_osworld_file_cache_url()` 会执行以下操作：

1. 检查 URL 是否属于 `ubuntu_osworld_file_cache/resolve/main/`。
2. 读取 `OSWORLD_FILE_CACHE_AZURE_BASE_URL`。
3. 保留 `resolve/main/` 后面的相对路径。
4. 删除原 URL 的 query string 和 fragment。
5. 附加 Azure SAS token。

该 rewrite 已用于：

- task setup 的文件下载；
- evaluator 的 cloud file 下载；
- Google Drive setup 中上传文件前的资源下载；
- Chrome history setup 所需数据库文件的下载。

下载后的文件仍会进入 Custom OSWorld 的本地 cache 目录；命中本地 cache 时不会重复下载。

## 5. 配置验证

### 5.1 验证 URL rewrite

在 Custom OSWorld 根目录执行：

```bash
python - <<'PY'
from desktop_env.utils.file_cache_mirror import rewrite_osworld_file_cache_url

source = (
    "https://huggingface.co/datasets/xlangai/"
    "ubuntu_osworld_file_cache/resolve/main/"
    "chrome/44ee5668-ecd5-4366-a6ce-c1c9b8d4e938/"
    "history_empty.sqlite?download=true"
)

result = rewrite_osworld_file_cache_url(source)
print(result)
assert ".blob.core.windows.net/" in result
assert "download=true" not in result
PY
```

输出应以 `OSWORLD_FILE_CACHE_AZURE_BASE_URL` 开头，并保留 `chrome/.../history_empty.sqlite` 相对路径。

### 5.2 验证 Blob 可下载

```bash
BASE="${OSWORLD_FILE_CACHE_AZURE_BASE_URL%/}"
SAS="${OSWORLD_FILE_CACHE_AZURE_SAS_TOKEN#\?}"

curl --fail --location --output /tmp/history_empty.sqlite \
  "${BASE}/chrome/44ee5668-ecd5-4366-a6ce-c1c9b8d4e938/history_empty.sqlite?${SAS}"

test -s /tmp/history_empty.sqlite
```

验证时不要使用 `curl -v`，避免 SAS token 被写入日志。

## 6. 常见问题

### URL 仍指向 Hugging Face

- `OSWORLD_FILE_CACHE_AZURE_BASE_URL` 未设置或为空；
- 环境变量没有传入实际运行 Custom OSWorld 的 Python 进程；
- 原始 URL 不属于当前支持的 `ubuntu_osworld_file_cache` 前缀。

### HTTP 403

- SAS token 已过期；
- SAS 缺少 Blob read 权限；
- SAS 的生效时间晚于当前机器时间；
- base URL、container 或 SAS 所属 storage account 不匹配。

### HTTP 404

- Blob mirror 没有保留 `resolve/main/` 后面的完整相对路径；
- 文件名大小写不一致；
- Blob 名称中的空格或特殊字符与原始 URL 不一致。

### 修改配置后仍使用旧文件

Custom OSWorld 会优先复用本地 cache。需要强制重新下载时，应在没有任务运行的情况下删除对应 cache 文件，然后重新执行任务。

## 7. 安全建议

- 只授予读取 file cache 所需的最小权限；
- 为 SAS 设置合理的过期时间并定期轮换；
- 不要把 SAS token 提交到 Git；
- 不要在日志、异常信息或命令历史中输出完整 SAS URL；
- 若泄露 SAS token，应立即撤销或轮换。
