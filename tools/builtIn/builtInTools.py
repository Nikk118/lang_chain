from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools import ShellTool

search =DuckDuckGoSearchRun()
shell=ShellTool()
# print(shell.invoke('python --version'))
# print(search.invoke("yestarday ipl news"))