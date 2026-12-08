# 论文二数据与代码发布候选包 v0.1

**尚未公开发布，不代表已获得作者/单位授权或DOI。**

包含19组OpenSees工况49,902个数值状态、V85独立诊断数据、Stop-NR-Pair、Yield-NR、Bouc–Wen及GRU的归档代码、9组GRU权重及84组实测试件模型评价。附815/1015有限元复现程序及汇总审计表。

数据权限：Kawashima数据CC BY 4.0，已保留署名与DOI；PEER 815/1015原始数据和逐点曲线不再分发。读者需从DATA_SOURCES.md列出的官方地址下载两个TXT到private_inputs目录。不得上传private_inputs及后续生成的混合数据或逐点预测。

## Windows复现（解压后在CMD中逐条输入）
```
python -m pip install -r requirements.txt
python prepare_peer_inputs.py
cd experimental
python replay_archived.py
```
该路径加载已训练的参数及权重，检查84组力和路径净外功指标；不是重新训练。历史训练脚本benchmark.py、gru.py和complete_gru.py也已提供，运行前备份归档结果。

数值模型：返回根目录，进入numerical并执行python run.py。该程序从49,902个归档状态重训数值AI模型，不重跑全部19个原始有限元工况。

构件模型：mechanics各阶段脚本保留，需额外安装OpenSeesPy（底层OpenSees 3.8.0）。先运行根目录prepare_peer_inputs.py。P2-11A07先运行anchor_screen.py再执行run_interface.py；P2-11A06的材料曲线筛选screen.py需要另行取得合法的材料数字化输入，候选参数已固定在cases.json。GCI修正脚本需要用户生成的原始计算ZIP。

实际本轮检查：本地用历史归档PEER输入构造TXT测试夹具（不是重新网络下载），通过四旧试件数值指纹匹配，84组冻结模型指标全部复算通过。未重新运行19组有限元或九组训练，未测试一个全新电脑上的依赖安装。

发布流程：作者确认权属、许可及作者信息→建立私有GitHub仓库→检查文件→转公开→Zenodo归档→获得真实DOI→更新论文声明。详见RELEASE_CHECKLIST.md。
