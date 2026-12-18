<div align="center">
  <p>
    <img src="docs/assets/images/tracecite-logo-readme.png" alt="TraceCite Logo" width="270">
  </p>
  <p>
    <b>TraceCite（引迹）· Evidence-Grounded Scholar Citation Audit System</b>
  </p>
  <p>
    <a href="https://hengtaowu.github.io/TraceCite/"><img src="https://img.shields.io/badge/🌐-Project%20Page-4C78D0" alt="Project Page"></a>
    <a href="#快速开始"><img src="https://img.shields.io/badge/📦-Quick%20Start-5D82C7" alt="Quick Start"></a>
    <img src="https://img.shields.io/badge/-Python%203.11%2B-3776AB?logo=python&logoColor=white&labelColor=555555" alt="Python 3.11+">
    <img src="https://img.shields.io/badge/🤖-Agno%20AgentOS-1F2124?labelColor=555555" alt="Agno AgentOS">
    <img src="https://img.shields.io/badge/🔌-MCP%20%2B%20Skills-199A4D?labelColor=555555" alt="MCP + Skills">
  </p>
</div>

---

## ✨ 核心特性

- **多源检索与同名消歧**：联合 OpenAlex、Semantic Scholar、arXiv 与 Crossref 获取发表后引用关系，结合 ORCID、主页、机构历史与合著者网络完成消歧去重。
- **SQLite 增量缓存与双 MCP 协同**：本地持久化已精读记录并按缺口并发解析；主链接遇 403 时通过 `paper-search-mcp` 检索预印本，并通过 `docling-mcp` 与 Docling 分章节提取引用锚点。
- **两阶段引文审查与学者核验**：初审模型定位语境后，正向条目由独立复核模型二次质询核对；同步核验第一/通讯作者的院士及国际学术组织 Fellow 公开来源。
- **学术克制门控与开源生态追踪**：主体正向摘要仅采纳「方法采用」「方法扩展」「明确正面评价」，其余背景提及、基线对比、仅数据集复用与无全文记录统一写入过滤说明表；同步采集 GitHub 与 Hugging Face 生态指标。


## 🧠 系统架构

<p align="center">
  <img src="docs/assets/images/fig1_architecture.png" alt="TraceCite 系统架构图" width="860">
</p>
<p align="center">
  <sub>TraceCite 系统架构与多智能体并行执行流程。</sub>
</p>

## 🛠️ 快速开始

需要 Git、Python 3.11+、[uv](https://docs.astral.sh/uv/)、Node.js 18+，以及用于 A4 PDF 打印的 Microsoft Edge / Chrome / Chromium。

```bash
# 1. 克隆仓库并进入项目目录
git clone https://github.com/HengtaoWu/TraceCite.git
cd TraceCite

# 2. 创建配置文件、安装依赖、下载解析模型并构建前端
cp .env.example .env
uv sync --locked
uv run docling-tools models download --output-dir .cache/docling-models layout tableformer
npm --prefix frontend ci
npm --prefix frontend run build

# 3. 启动本地服务并打开 http://127.0.0.1:8000
uv run scholar-agent serve --open-browser
```

使用模型审查前，在项目根目录的 `.env` 中配置 `OPENAI_PROJECT_KEY` 或兼容 Chat Completions 的服务参数。修改配置后重启本地服务。

也可以在项目根目录通过命令行运行单次调研并导出报告。

```bash
uv run scholar-agent run --name "Kai Yu" --affiliation "Shanghai Jiao Tong University" --max-reps 3 --max-cites 12
```

---

## 👥 团队成员

- [Hao Li](https://github.com/Magma1010)
- [Chengze Yuan](https://github.com/ETTTE1)
- [Hengtao Wu](https://github.com/HengtaoWu)

---

## 🙏 致谢

- **[Agno](https://github.com/agno-agi/agno)**：提供 AgentOS 运行时、多智能体团队编排、MCP 工具挂载与本地 Skills 加载能力。
- **MCP 与文档解析**：感谢 **[paper-search-mcp](https://github.com/openags/paper-search-mcp)** 与 **[Docling](https://github.com/docling-project/docling)**（**[docling-mcp](https://github.com/docling-project/docling-mcp)**）提供预印本补查与结构化 PDF 分章节解析支持。
- **开源学术 Skills**：`skills/` 目录基于 **[research-agent-skills](https://github.com/KalarisLabs/research-agent-skills)** 接入 `citation-verification`、`fulltext-acquisition`、`literature-review`、`paper-lookup` 与 `paper-search`，为文献核验与全文获取提供规范流程参考。
- **开放学术数据源**：感谢 [OpenAlex](https://openalex.org/)、[Semantic Scholar](https://www.semanticscholar.org/)、[arXiv](https://arxiv.org/)、[Crossref](https://www.crossref.org/)、[Unpaywall](https://unpaywall.org/)、[GitHub](https://github.com/) 与 [Hugging Face](https://huggingface.co/) 提供的开放接口与元数据支持。
