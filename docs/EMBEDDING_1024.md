# 1024 维算什么水平

问题：工具市场（14,862 条资源）的向量腿用 1024 维，这个数字在 2026 年底是什么位置？

结论先说：**1024 维是这条链路上的天花板，不是我们挑的**。服务端把
Qwen3-Embedding-8B 也压成 1024 维返回，所以在当前网关后面，换多大模型都拿不到更宽的向量。

## 1. 本机实测：维度不随模型变

同一句探针文本，`POST https://aiping.cn/api/v1/embeddings`：

    模型                    返回维度   单条耗时
    Qwen3-Embedding-0.6B    1024       0.54 - 0.63 s
    Qwen3-Embedding-4B      1024       0.83 s
    Qwen3-Embedding-8B      1024       0.68 - 1.02 s
    text-embedding-v1       1536       被 EMBED_DIM 拦下

只有 text-embedding-v1 给出不同维度。Qwen3-Embedding 原生支持 32-4096 的输出维度
（MRL 可截断），这条网关显然固定在 1024。

## 2. 确定性实测：8B 逐字节确定，0.6B 不是

同一段文本取两次：

    0.6B   cos(A, A') = 0.999784      有 1.8e-4 抖动
    8B     cos(A, A') = 1.000000      逐字节相同
    0.6B   cos(A, C)  = 0.1830        C 是不相关文本
    8B     cos(A, C)  = 0.3334

抖动很小不影响排序，但它说明 0.6B 没有落在同一个确定性后端上（批处理或量化差异）。
**做可复现的评测必须用 8B**，否则同一份评测跑两遍给两个数。

## 3. 检索质量实测

25 条查询（每条取工具自己的 description 前 280 字当需求陈述，random.seed(11)），
在 14,862 条索引上：

    腿                  hit@1    hit@5    25 条耗时
    dense (1024, 0.6B)  0.920    0.960    3.7 s
    bm25                0.960    0.960    12.1 s
    hybrid (RRF)        0.960    0.960    16.3 s

样本只有 25 条，只能说明"能一起用"，不能说明 dense 更好。更硬的证据是这一条：

    查询 "read a local file from disk"
      bm25    top1 = tool:read_local_file (28.2)
      dense   top1 = tool:persist_probe   (1.000)

dense 在这里错了。索引里有大量 *_probe 探针工具，description 是
"survives a restart" 一类短句，语义上和"读个文件"接近。**纯向量会丢掉名字里的
专有信号** —— 这正是 hybrid 存在的理由，也是 build_resource_text 为什么给 name 乘 3。

## 4. 所以 1024 维算什么水平

按 2026 年底公开模型比：

    维度         代表                                        位置
    1536         OpenAI text-embedding-3-small / ada-002      上一代默认
    1024         Qwen3-Embedding、BGE-M3                      当前主力档
    2048-2560    Qwen3-Embedding 大模型原生、NV-Embed-v2      前沿档
    3072-4096    text-embedding-3-large、E5-Mistral           天花板那一档

1024 属于**当前主力档**，不是落后者，也绝不是前沿。在 1.5 万条短文档
（平均 241 字符）、要和 bm25 混的场合，1024 维的召回已经饱和：三条腿的 hit@5
都是 0.96，**再宽的向量不会让这个数字变好**。瓶颈不在维度，在别处。

## 5. 要变强，先别加维度

按收益从大到小：

1. **给评测一个真人标注集**。现在的查询是工具自述，等于用答案造问题，
   hit@1 0.96 里有一部分是自证。没有标注集，"哪条腿更好"永远说不清。
2. **状态先验进排序**。draft 14,777 条与 active 3 条同权竞争，
   这是 retrieval.py 里 state_boost 要解决的，比换模型便宜得多。
3. **名字与标识符单独一路**。用户已经把 read_local_file 说出口时，不该交给余弦去判。
4. 最后才是换 8B，而且必须全量重灌：collections 把 dim 与 model_id 钉死，
   混模型即 refuse。向量空间混用产生的分数是噪声，而噪声比 bm25 单腿更糟。

---
复现命令见 `experiments/results/retrieval_1024_baseline.json`（三腿 hit 率原始数字）。
