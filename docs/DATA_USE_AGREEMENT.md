# GW3633 & KH23 数据使用协议（中英双语版）
# GW3633 & KH23 Data Use Agreement (Bilingual)

> **适用数据集 / Covered Datasets：** `GW3633`（3,633 对京冀明长城共配准现代亚米级双时相无地理坐标像对、三态变化掩膜与单期墙体掩膜）与 `KH23`（含 `KH-Train9` 与 `KH-Eval14`：23 条 1972–1974 年 KH-9 侦察底片至现代跨半世纪廊道、去地理坐标纯像素 TIFF 影像及 98 处专家核验像素空间变化标注与掩膜），版本 `v1.0`
> **托管与访问模式 / Hosting & Access Mode：** Hugging Face 人工审批制受控访问（Manual-Approval Gated Dataset）— <https://huggingface.co/datasets/TanWeiJie123/GW3633-KH23>  
> **审批开放时间 / Approval Schedule：** 本数据集将在关联论文正式发表后开放审批获取，论文发表前的访问申请将不予审批通过（Access requests will be approved only after the associated manuscript is formally published; requests submitted prior to publication will not be approved）。
> **永久引用标识符 / Permanent DataCite DOI：** [`10.57967/hf/12488`](https://doi.org/10.57967/hf/12488)
> **数据许可 / License：** `CC BY-NC-SA 4.0`（附加本协议之非商业、禁止二次分发与文物保护条款 / Subject to the non-commercial, non-redistribution, and heritage-protection terms below）

在 Hugging Face 数据集页面提交访问申请、下载或使用本数据集（以下简称“数据集”）前，请申请人（以下简称“使用方”）仔细阅读以下全部条款。提交访问申请或下载使用本数据集，即视为使用方已完整阅读、充分理解并同意严格遵守本协议全部约定。

By submitting an access request on Hugging Face, downloading, or using the **GW3633** and **KH23** benchmark datasets (collectively, the "Dataset"), the applicant (the "User") acknowledges that they have read, understood, and agreed to be legally and ethically bound by all terms below.

---

### 第一条 许可使用范围（仅限非商业学术研究与遗产保护）
### Article 1. Permitted Use (Non-Commercial Academic Research & Heritage Conservation Only)

1. 本数据集仅授予使用方**非排他性、不可转让、不可再许可**的使用权，**严格限定于非商业性质的科学研究、算法评测、教学演示及无损文化遗产保护研究**。
2. 未经数据集发布方书面授权，**严禁**将本数据集（包括多时相现代卫星影像、历史 KH-9 配准影像、变化掩膜、单期墙体掩膜、变化成因矢量以及基于本数据集训练的模型权重或衍生数据产品）用于任何商业产品开发、商业服务、付费 API、商业数据库构建或其他营利性活动。

1. The Dataset curators grant the User a **non-exclusive, non-transferable, non-sublicensable** license to use the Dataset **solely for non-commercial academic research, algorithmic benchmarking, educational instruction, and non-destructive cultural heritage conservation studies**.
2. Without prior written permission from the Dataset curators, **any commercial use** — including commercial product development, paid services, commercial APIs, proprietary databases, or for-profit deployment of the Dataset or its derivatives — is **strictly prohibited**.

---

### 第二条 禁止二次分发与第三方再托管
### Article 2. Prohibition on Redistribution and Re-Hosting

1. 使用方**不得**以任何形式将本数据集的全部或部分内容向未获授权的第三方传播、共享、转售、镜像或重新上传至任何公开或半公开网站、网盘、代码仓库或第三方数据平台（如 GitHub、其他非官方 Hugging Face 仓库、Kaggle、网盘公开链接等）。
2. 同课题组之外的合作者或其他研究人员如需使用本数据集，须由其本人通过官方 **Hugging Face** 数据集页面独立提交访问申请并同意本协议。
3. 课题组内部仅限在指导教师或项目负责人监督下、直接参与同一非商业研究项目的成员在本地受控存储内使用，项目负责人须对组内合规使用承担连带管理责任。

1. The User shall **not** redistribute, share, resell, mirror, or re-upload the Dataset (in whole or in part) to any unauthorized third party or any public/semi-public website, cloud drive, code repository, or third-party data platform.
2. External collaborators and other researchers who wish to access the Dataset must submit their own individual access requests through the official **Hugging Face** gated dataset repository and independently accept this Agreement.
3. Within a single research group, access is restricted to group members directly participating in the approved non-commercial project on controlled local storage under the supervision of the Principal Investigator, who bears responsibility for ensuring compliance.

---

### 第三条 文化遗产保护、地理空间合规与第三方上游许可
### Article 3. Cultural Heritage Protection, Geospatial Compliance, and Upstream Licenses

1. 本数据集涵盖中国北京市与河北省明长城廊道的多时相亚米级光学遥感影像、1972–1974 年解密 KH-9 历史影像及专家标注。使用方须严格遵守《中华人民共和国文物保护法》、测绘地理信息相关法律法规以及国际文化遗产保护伦理准则（如《威尼斯宪章》）。
2. **严禁**利用本数据集中的地理坐标、廊道轨迹或变化标注从事任何危害、破坏、非法勘探、盗掘、非法测绘或妨碍长城文化遗产保护的行为。
3. 在公开发表的学术论文、报告或演示文稿中展示局部样本可视化时，仅允许出于学术分析目的展示必要的实验插图，不得在公开材料中整理或泄露可能危及文物本体安全的敏感定位清单。
4. 使用方在获取外部公开对照数据集或预训练权重（如 DINOv3、SAM 3、WRCD、USGS KH-9 Hexagon）时，须独立遵守各上游数据与模型提供方的许可协议。

1. The Dataset covers protected Ming Dynasty Great Wall corridors across Beijing and Hebei Province, China, pairing multitemporal sub-meter optical imagery and declassified 1972–1974 KH-9 archival imagery with expert annotations. The User must comply with the Law of the People's Republic of China on the Protection of Cultural Relics, applicable geospatial/surveying regulations, and international heritage conservation ethics (e.g., the Venice Charter).
2. The User shall **never** use coordinates, corridor trajectories, or change annotations in the Dataset for any activity that endangers, damages, facilitates unauthorized disturbance/excavation of, or compromises the preservation of cultural heritage sites.
3. Visual examples shown in academic publications or presentations must remain strictly for scholarly illustration and must not compile or expose sensitive site-location inventories that could pose security risks to heritage monuments.
4. Users downloading third-party upstream datasets or pretrained weights (e.g., DINOv3, SAM 3, WRCD, USGS KH-9 Hexagon) must independently comply with their respective upstream licenses.

---

### 第四条 实名机构申请、审批与权限撤销
### Article 4. Institutional Application, Review, and Revocation

1. 在 Hugging Face 提交访问申请时，使用方须在受控申请表单中如实提供**真实姓名、所属高校/科研院所或文保机构名称、官方机构邮箱**及**具体研究用途说明**。使用匿名信息、虚假身份或免费公共邮箱且无法核实科研身份的申请将被拒绝。
2. **审批开放节点：** 本数据集将在关联论文正式发表后开始审批通过；在论文正式发表前提交的任何访问申请将不予审批通过。
3. 数据集发布方保留对每份访问申请进行审核批准或拒绝的权利；若发现使用方违反本协议任何条款，发布方有权随时在 Hugging Face 撤销其访问权限并要求立即删除本地留存的数据副本。

1. When submitting a gated access request on Hugging Face, the User must provide truthful information in the request form, including **full name, academic/research/conservation institution, official institutional email address**, and a **concise statement of intended research purpose**. Anonymous requests or applications with unverifiable affiliations may be declined.
2. **Post-Publication Approval Schedule:** Access requests will be reviewed and approved **only after the associated WallTopoCD manuscript is formally published**. Any access request submitted prior to formal publication will **not** be approved.
3. The Dataset curators reserve the right to approve or decline any application and to **revoke access on Hugging Face at any time** if a violation of this Agreement is identified, in which case the User must promptly delete all local copies of the Dataset.

---

### 第五条 署名与引用义务
### Article 5. Attribution and Citation

1. 凡基于本数据集产出的学术论文、学位论文、技术报告、开源基准或学术演示，均须明确注明数据来源为 **GW3633** 与/或 **KH23**，并引用本项目官方数据集页面（<https://huggingface.co/datasets/TanWeiJie123/GW3633-KH23>，DOI: `10.57967/hf/12488`）、代码仓库（<https://github.com/Greatwallmaker/WallTopoCD>）以及后续正式发表的关联学术文献。
2. 如使用方基于本数据集衍生出新的非商业学术标注或评测工具，建议遵循相同的 `CC BY-NC-SA 4.0` 共享原则，且不得二次分发原始影像。

1. Any scholarly publication, thesis, technical report, open-source benchmark, or presentation utilizing the Dataset must explicitly acknowledge **GW3633** and/or **KH23** and cite the official dataset repository (<https://huggingface.co/datasets/TanWeiJie123/GW3633-KH23>, DOI: `10.57967/hf/12488`), code repository (<https://github.com/Greatwallmaker/WallTopoCD>), and associated scholarly publication once publicly available.
2. Any non-commercial academic annotations or evaluation benchmarks derived from the Dataset should be shared under compatible `CC BY-NC-SA 4.0` terms without redistributing the original imagery.

---

### 第六条 免责声明与违约责任
### Article 6. Disclaimer and Liability

1. 本数据集按“现状”（"AS IS"）提供，发布方不对数据的绝对完整性、无误差性或对特定工程/商业用途的适用性作任何明示或默示担保。
2. 因使用方使用本数据集或违反本协议引发的一切法律责任、损失或纠纷，由使用方自行承担，数据集发布方及所属单位不承担任何直接或间接责任。
3. 本协议以中文与英文双语书就，两种文本具有同等约束力；如两种文本在解释上存在细微差异，以更严格保护文化遗产与禁止商业滥用的条款解释为准。

1. The Dataset is provided **"AS IS"** without warranty of any kind, express or implied, regarding completeness, accuracy, or fitness for any particular engineering or commercial purpose.
2. The User assumes full responsibility for any legal liability, damages, or disputes arising from their use of the Dataset or breach of this Agreement; the curators and their affiliated institutions bear no direct or indirect liability.
3. This Agreement is executed in both Chinese and English with equal force. In the event of any discrepancy in interpretation, the interpretation offering stricter cultural heritage protection and non-commercial compliance shall prevail.

---

## 附录：Hugging Face 受控访问申请字段说明 / Appendix: Hugging Face Gated Access Form Fields

请登录您的 **Hugging Face** 账号，打开官方数据集页面（<https://huggingface.co/datasets/TanWeiJie123/GW3633-KH23>）并完整填写内置申请表单（所有字段均支持英文或中英双语填写）：

```text
1. Full Name / 姓名: [Your Full Name]
2. Institution or Organization / 所属高校、科研院所或文保机构: [University / Research Institute / Heritage Agency]
3. Official Institutional Email / 官方机构邮箱: [name@university.edu]
4. Country / 国家或地区: [Select from dropdown]
5. Intended Use / 研究用途: [Non-commercial Academic Research / Cultural Heritage Conservation / Graduate Thesis]
6. Supervisor or PI Name & Email (required for students) / 导师或项目负责人姓名及邮箱: [Name & Institutional Email]
7. Brief Research Purpose / 非商业科研或文保用途简介: [2-4 sentences describing your non-commercial study]
8. Agreement Checkbox / 协议确认勾选: Tick the checkbox confirming compliance with this Data Use Agreement
```
