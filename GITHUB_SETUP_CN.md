# P2-18 GitHub 私有仓库操作说明（V0.2）

**候选包尚未获授权公开，不含新训练或新有限元结果。** 本次只新增发布校验与暂存保护工具，不修改研究数据。

1. 在全新目录解压 V0.2。不要在此前运行过模型的目录直接操作。CMD 切换到解压后的根目录。
2. `git --version`；若未安装，从 https://git-scm.com/download/win 获取 Git for Windows。
3. 逐行运行：

```cmd
python release_preflight.py
git init -b main
python release_preflight.py --stage
git status --short
```

暂存工具只加入 SHA256 清单及清单自身，拒绝额外已跟踪文件，并逐字节核查 Git index。`.gitattributes` 禁用文本行尾转换，以保持清单哈希。不要用 `git add .`。校验不等同版权审查；新环境安装、原始有限元求解复现及作者授权仍待完成。

4. 在 https://github.com/new 新建仓库，建议 `rc-pier-hysteresis-reproducibility`，选择 Private，不勾选 README、.gitignore 或许可证。先不上传；得到作者和单位许可后，检查所需的第三方派生成果授权，再进行私有上传。
5. 若已获得私有上传许可，在根目录执行 `git commit -m "Initial research reproducibility candidate"`，从 GitHub 页面复制真实 HTTPS 地址，执行 `git remote add origin 实际复制的URL`，再执行 `git push -u origin main`。首次使用 Git 可能要求设置用户名称、邮箱及登录；不在文件中保存密码或令牌。没有授权不要执行上传。
6. 正式发布前填写作者、单位、ORCID、许可证，核实派生数据与权重的许可。清理/修改文件后需重新建立并校验 SHA256 清单，不能跳过不匹配。完成审核后才将仓库转为公开，并在 Zenodo 连接仓库、创建正式 Release、获取 DOI。不要把候选包当作正式发布。

官方说明：https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github
Zenodo：https://help.zenodo.org/docs/github/archive-software/github-upload/
