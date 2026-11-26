# 口述影像声轨混音服务

为展映影片制作口述影像（Audio Description）声轨的 HTTP 服务。上传原声 WAV、
对白时段与最多 32 条口述（每条含长、短两版录音和一个可播时段），服务自动为
每条口述选择一个版本并安排播放位置，在**全部口述都能完整播放**的前提下
**最大化长版保留数量**，输出混音 WAV 与排程清单。

- Web 框架：FastAPI（交互式文档 `/docs`，可直接在页面上传文件）
- 音频：48 kHz / 16 位 / 单声道 PCM WAV，`numpy` 做 int32 求和 + 饱和限幅
- 排程：动态规划，O(n²)，n ≤ 32
- **试播**：用混音任务号开场，按采样数领取带起止标记的可播放 WAV 段；
  主持人填最迟暂停采样位置，服务依据清单中的对白/口述时段找期限内、
  其后至少 500 ms 连续空档的最早停点；并发取段不重不漏，封装失败不消耗采样
- 部署：Docker Compose

## 约束与规则

1. 所有时段以**毫秒**给出，半开区间 `[start, end)`（含起点、不含终点）。
2. 每条口述必须二选一（长版或短版），在自己的可播窗口内**连续完整**播放。
3. 口述按上传顺序**依次**播放，彼此不能重叠；也不能与任何对白时段重叠
   （端点相等允许，因为区间半开）。
4. 混音 = 原声采样 + 口述采样，相加后按 int16 饱和限幅（-32768 / 32767），
   不发生回绕；原声未叠加区域的采样与总长度保持不变。
5. 若任意一条口述在任何版本组合下都排不下，返回 `422` 且**不生成混音、不建任务**。
6. 毫秒与采样在 48 kHz 下为固定整数比（1 ms = 48 采样），全程整数无损换算。

## 启动

```bash
docker compose up --build
# 服务监听 http://localhost:8000
# 接口文档（可上传试跑）: http://localhost:8000/docs
```

本地无 Docker 时可直接运行：

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 接口

### `POST /api/mix` — 上传素材并生成混音（`multipart/form-data`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `plan` | JSON 字符串 | 对白时段与各条口述的可播窗口，结构见下 |
| `original` | WAV 文件 | 原声，48kHz/16bit/单声道 PCM |
| `long_files` | WAV 文件 × n | 各条口述的长版录音，**字段重复 n 次**，顺序与 `narrations` 对应 |
| `short_files` | WAV 文件 × n | 各条口述的短版录音，**字段重复 n 次**，顺序与 `narrations` 对应 |

`plan` 结构：

```json
{
  "dialogue": [
    {"start_ms": 1500, "end_ms": 3000}
  ],
  "narrations": [
    {"id": "ad1", "window_start_ms": 0, "window_end_ms": 8000},
    {"id": "ad2", "window_start_ms": 0, "window_end_ms": 8000}
  ]
}
```

curl 示例：

```bash
curl -X POST http://localhost:8000/api/mix \
  -F 'plan={"dialogue":[],"narrations":[{"id":"ad1","window_start_ms":0,"window_end_ms":5000}]}' \
  -F "original=@original.wav;type=audio/wav" \
  -F "long_files=@ad1_long.wav;type=audio/wav" \
  -F "short_files=@ad1_short.wav;type=audio/wav"
```

成功返回 `201`，内含 `job_id`、长/短版计数、完整清单 `manifest` 与下载地址。
清单每条记录：序号、id、所选版本（`long`/`short`）、起止采样位置、起止毫秒、
时长、所属窗口。

### 其他接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/jobs/{id}` | 任务摘要与清单 |
| GET | `/api/jobs/{id}/manifest` | 清单 JSON |
| GET | `/api/jobs/{id}/mix.wav` | 下载混音 WAV |
| DELETE | `/api/jobs/{id}` | 删除任务 |
| GET | `/health` | 健康检查 |
| GET | `/docs` | Swagger UI（可直接上传） |

任务保存在内存中（上限 64 个，LRU 淘汰，TTL 1 小时）。

## 试播：主持人临时插话约停

主持人要插话时，试播必须等当前对白和口述都说完、并留出足够空档再停。
全部操作都能在 `/docs` 的 **试播 Preview** 分组里直接调用。

### 典型流程

```text
POST   /api/jobs/{job_id}/previews      用混音任务号开一场试播（从采样 0 / 片头开始）
POST   /api/previews/{sid}/segments     body {"samples": 48000} 取 1 秒 WAV 段
POST   /api/previews/{sid}/stop         body {"deadline_sample": 480000} 填最迟暂停位置
POST   /api/previews/{sid}/resume       到点暂停后，从停点续取
GET    /api/previews/{sid}              查看首个未交付采样、停点、状态
```

### 取段：按所需采样数，每段标明起止

`POST /api/previews/{sid}/segments`，JSON body：

```json
{"samples": 48000}
```

返回 JSON 含 `start_sample` / `end_sample`（半开区间，右端不含）、
`start_ms` / `end_ms`、`sample_count`、`wav_base64`（解码即为独立可播放的
48kHz/16bit/单声道 WAV）、`wav_url`（可 GET 回取音频）、`status`、`paused`、
`stop_point` 等。加 `?format=wav` 则直接返回 `audio/wav`，起止采样同时写在
响应头 `X-Start-Sample` / `X-End-Sample` 中。采样不足时返回段会自然变短。

### 约停规则（`app/preview.py: find_earliest_stop`）

`POST /api/previews/{sid}/stop`，body
`{"deadline_sample": <主持人可接受的最迟暂停采样位置>}`
（也接受 `deadline_ms`、`latest_pause_sample` 等常见字段名，以及
`?deadline_sample=` 查询参数）。

设当前**首个未交付采样**为 `c`，清单中对白与口述合并后的人声区间为 `O`，
从 `c` 起线性扫描最早的 `p`，使得：

1. `[p, p+24000)`（500 ms × 48 采样/ms）与所有 `O` 不相交——停点后至少有
   **500 ms 连续空档**；若 `c` 已处在足够长的空档中，`p = c`（立即停），
   否则 `p` 会让到挡住空档的那段对白/口述结束处（**等说完**）；
2. `p + 24000 <= total_samples`（片尾也要留得满 500 ms）；
3. `p <= deadline_sample`（**期限内**，边界包含）。

成功返回 `200` 且 `booking.booked=true`，给出 `stop_point` 与毫秒值。
期限内找不到时仍返回 `200`，但 `booking.booked=false`，`reason` 为
`past_deadline` 或 `no_safe_gap`，并附 `earliest_possible_stop` 与中文
`message` 提示；**不写入停点，试播照常取段**。

**一次只约一个停点**：已有在途/已到达停点时再次 `POST /stop` 返回
`409 stop_already_booked`。可 `DELETE /api/previews/{sid}/stop` 取消尚未到达
的停点后重约；已到点暂停的停点不能取消，只能 resume。

### 跨点截断、到点暂停、续取

- 取段区间跨过 `stop_point` 时，**只交付停点前的采样**（响应中
  `end_sample == stop_point`、`truncated_for_stop=true`、`reached_stop=true`），
  会话进入 `status=paused`；暂停期间再取段返回 `409 preview_paused`。
- `POST /api/previews/{sid}/resume` 幂等，清除本次停点，下一段从
  `stop_point` 开始，主持人可再约下一个停点。

### 并发、封装失败与“封装期间约停”

实现采用“**空闲区间表 + 在途认领**”（`app/preview.py: PreviewSession`）：

- 取段先在锁内原子认领连续区间，再在锁外做 WAV 封装。N 路并发取段得到的区间
  两两不交，成功段排序后首尾相接、恰好覆盖 `[0, total_samples)`，**不重不漏**。
- WAV 封装抛错（或测试钩子 `fail_packaging: true` / 请求头
  `X-Inject-Packaging-Failure: 1`）时，认领区间**完整归还，不消耗采样**：
  响应 `500 wav_packaging_failed` 且 `detail.samples_consumed=false`，
  随后重试会从原起点重新交付。
- 封装期间约停不需要等封装结束：约停与段提交在同一把锁上线性化。**先约成的
  停点会约束所有尚未提交交付的段**，包括已经在封装中的跨点段——提交时按当前
  停点改封前缀，未交付尾部归还。测试钩子 `package_delay_ms`（body）或
  `X-Inject-Packaging-Delay-Ms` 请求头可在 `/docs` 里人工复现这个竞态
  （上限 10 秒，仅延迟本次调用）。

试播会话同样只存内存（上限 256 场，TTL 1 小时；每段保留 WAV 供 `wav_url`
回取，单场保留总量上限 64 MiB）。

### 真机演练脚本

服务启动后，另开终端：

```bash
pip install httpx numpy
python scripts/trial_preview.py http://127.0.0.1:8000
```

脚本会自动建任务并验证：起止标记/WAV 可解码、封装失败不消耗采样、期限内无
停点、一次一个、跨点截断/暂停/resume、**封装 2 秒期间约停**的竞态，以及
12 路并发取段首尾相接覆盖全片（实测 28 项检查全部通过）。

### 错误码

- `400`：请求本身不合法（plan JSON 错误、文件数不匹配、非 48kHz/16bit/单声道
  PCM、窗口超出原声长度、窗口比短版还短、口述超过 32 条等）。
- `422`：请求合法但**排程无解**，`detail` 中给出排不下的是第几条及其 id、原因；
  此时不会产生任何混音或任务。
- `404`：任务不存在或已过期；试播会话不存在/已过期；回取的 WAV 段不存在。
- `409`（试播）：`preview_paused`（已到停点，先 resume）、`preview_ended`
  （已到片尾）、`stop_already_booked`（已有一个停点）、
  `stop_point_before_segment`（并发下该在途段整体位于新停点之后，采样已归还）。
- `500`（试播）：`wav_packaging_failed`，封装失败且不消耗采样。
- 约停“期限内找不到停点”不是错误：HTTP `200` + `booking.booked=false`。

## 排程算法（`app/solver.py`）

把每条口述抽象为：窗口 `[w_start, w_end)`、长版长度 `L_i`、短版长度 `S_i`。
对白区间先合并重叠/相接部分并按起点排序。

动态规划：处理完前 i 条、恰有 k 条长版时，`dp[k]` 记录第 i 条的**最早结束
采样**。对第 i 条分别尝试长、短两个版本，在不早于上一条结束点、不超出窗口、
不与对白相交的前提下求最早合法起点（线性扫描合并后的对白区间即可）；
新状态只保留最小结束点——更早结束对后续片段只会更宽松，不丢最优解。

- i 轮结束后若所有状态都不可达，说明第 i 条在任何版本组合下都放不下 → 无解。
- 全部处理完后取可达状态中最大的 k，即为最多长版数；回溯父指针得到版本选择，
  再正向重放得到每条的精确起止采样。

最优性已用暴力枚举（2^n 全部版本组合）在 60 组随机小实例上逐条对比验证
（见 `tests/test_brute_force.py`）。

## 测试

```bash
pip install -r requirements-dev.txt   # 或 pip install pytest httpx
python -m pytest tests/ -q
```

当前共 **106 个测试全部通过**。

- `test_solver.py`：长版让位、对白避让、窗口边界、半开区间相接、无解诊断等。
- `test_brute_force.py`：60 组随机实例的 DP/暴力枚举最优性对比 + 32 条上限性能。
- `test_api.py`：端到端上传、限幅（正/负饱和）、混音长度与未叠加区域不变、
  对白时段逐采样保持、422 无解、格式校验、任务生命周期、`/docs` 可用（82 个）。
- `test_preview.py`（24 个）：停点扫描（当前人声说完、500ms 空档、恰好
  500ms、片尾边界、期限判定、manifest 换算）；取段标记与 WAV 内容；封装失败
  回滚；8 线程并发取段首尾相接覆盖全片；先约停后并发排空再 resume；
  **封装期间约停的确定性竞态**与三个在途认领乱序提交时的停点前冲突归还；
  HTTP 端到端的约停/截断/409/resume、故障钩子、10 线程真实接口并发不重不漏、
  404 与 OpenAPI 注册。

真机 HTTP 演练见 `scripts/trial_preview.py`（28 项检查）。

生成演示素材：`python scripts/make_demo_assets.py <目录>`。

## 目录结构

```
app/
  __init__.py        # 常量（采样率、上限等）
  schemas.py         # plan 的 pydantic 模型与校验
  solver.py          # DP 排程求解器
  audio.py           # WAV 读写、int32 求和与饱和限幅
  jobs.py            # 内存任务存储（容量 + TTL）
  state.py           # job_store / preview_store 共享单例
  preview.py         # 试播会话、停点规划、区间认领/归还与并发状态机
  preview_schemas.py # 试播请求模型（多字段名兼容）
  preview_routes.py  # 试播 HTTP 路由（/docs “试播 Preview”分组）
  main.py            # FastAPI 应用与混音路由
tests/               # 106 个测试
scripts/
  make_demo_assets.py
  trial_preview.py   # 对运行中服务的真机 HTTP 演练（28 项检查）
Dockerfile
docker-compose.yml
requirements.txt
requirements-dev.txt
```

## 已知限制（缺项）

- 本环境没有 Docker CLI/daemon（也无 docker socket / podman），未能实际执行
  `docker compose up --build`；已用与 Dockerfile 相同的启动命令
  （`uvicorn app.main:app --host 0.0.0.0 --port 8000`）真机运行，并用
  `scripts/trial_preview.py` 完成全部场景验证；compose 文件本身未改动，
  仅做 YAML/配置静态校验。
- 任务与试播会话只存内存，重启即丢失，没有持久化与鉴权；任务 TTL 1 小时、
  容量 64 个，试播 TTL 1 小时、容量 256 场。
- 未做上传体积/总请求大小的硬性配额（依赖反向代理或 ASGI 服务器限制）。
- 混音为固定 48kHz/16bit/单声道，不做重采样或格式转换，不符合规格直接 400。
- 单实例部署，未考虑多副本下的任务/试播状态共享；试播状态要求同一 uvicorn
  进程（compose 默认单 worker，勿随意加多 worker）。
- 约停的“连续空档”按清单中的对白/口述时段判定（无人声即可，不要求数字静音）；
  停点后 500ms 必须位于混音总时长内，否则视为无安全停点。
- 故障注入字段（`fail_packaging` / `package_delay_ms`）是面向调用方自身会话的
  验证钩子，不跨会话、延迟上限 10 秒；生产环境如不需要可在路由中移除。
