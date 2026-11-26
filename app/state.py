"""进程内共享单例：混音任务存储与试播会话存储。

单独成模块是为了让 main 路由与 preview 路由拿到同一个 JobStore。
单实例部署；会话/任务均只存内存。
"""

from .jobs import JobStore
from .preview import PreviewStore

job_store = JobStore()
preview_store = PreviewStore()
