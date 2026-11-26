# 口述影像声轨混音服务

为展映影片制作口述影像（Audio Description）声轨的 HTTP 服务。上传原声 WAV、
对白时段与最多 32 条口述（每条含长、短两版录音和一个可播时段），服务自动为
每条口述选择一个版本并安排播放位置，在**全部口述都能完整播放**的前提下
**最大化长版保留数量**，输出混音 WAV 与排程清单。

- Web 框架：FastAPI（交互式文档 `/docs`，可直接在页面上传文件）
- 音频：48 kHz / 16 位 / 单声道 PCM WAV，`numpy` 做 int32 求和 + 饱和限幅
- 排程：动态规划，O(n²)，n ≤ 32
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

### 错误码

- `400`：请求本身不合法（plan JSON 错误、文件数不匹配、非 48kHz/16bit/单声道
  PCM、窗口超出原声长度、窗口比短版还短、口述超过 32 条等）。
- `422`：请求合法但**排程无解**，`detail` 中给出排不下的是第几条及其 id、原因；
  此时不会产生任何混音或任务。
- `404`：任务不存在或已过期。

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
pip install pytest
python -m pytest tests/ -q
```

- `test_solver.py`：长版让位、对白避让、窗口边界、半开区间相接、无解诊断等。
- `test_brute_force.py`：60 组随机实例的 DP/暴力枚举最优性对比 + 32 条上限性能。
- `test_api.py`：端到端上传、限幅（正/负饱和）、混音长度与未叠加区域不变、
  对白时段逐采样保持、422 无解、格式校验、任务生命周期、`/docs` 可用。

生成演示素材：`python scripts/make_demo_assets.py <目录>`。

## 目录结构

```
app/
  __init__.py     # 常量（采样率、上限等）
  schemas.py      # plan 的 pydantic 模型与校验
  solver.py       # DP 排程求解器
  audio.py        # WAV 读写、int32 求和与饱和限幅
  jobs.py         # 内存任务存储（容量 + TTL）
  main.py         # FastAPI 路由
tests/            # 82 个测试
scripts/          # 演示素材生成脚本
Dockerfile
docker-compose.yml
requirements.txt
```

## 已知限制（缺项）

- 本环境没有 Docker daemon，镜像未实际 `docker build` / `compose up` 运行，
  仅做了 compose 配置与 Dockerfile 的静态校验；服务本体通过 uvicorn 实跑验证。
- 任务只存内存，重启即丢失，没有持久化与鉴权；TTL 1 小时、容量 64 个。
- 未做上传体积/总请求大小的硬性配额（依赖反向代理或 ASGI 服务器限制）。
- 混音为固定 48kHz/16bit/单声道，不做重采样或格式转换，不符合规格直接 400。
- 单实例部署，未考虑多副本下的任务共享。
