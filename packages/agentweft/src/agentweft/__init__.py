"""AgentWeft（问语·智纬）：企业 Agent 应用框架。

框架不包含任何具体产品或业务。问语·智枢是使用它的公司级平台，依赖方向只能由平台指向框架。
"""

import os

# 检查点只允许还原流程状态中声明过的类型，防止被篡改的数据构造任意对象。
# LangGraph 在首次导入时读取该变量，因此必须在这里设置。
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
