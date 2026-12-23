from typing import Any, ClassVar

from pydantic import Field

from dynamiq.components.splitters.code import CodeParser, CodeSplitterComponent
from dynamiq.components.splitters.language import Language
from dynamiq.nodes.splitters.base import BaseSplitterNode


class CodeSplitter(BaseSplitterNode):
    """Code-aware splitter node.

    Uses language-specific separator presets for fast regex-based splitting. The
    optional ``parser="tree_sitter"`` mode splits on AST boundaries and needs the
    ``tree-sitter-languages`` package with ``tree-sitter<0.22``; if the parser cannot
    be loaded, the separator presets are used and a warning is logged.
    """

    component_cls: ClassVar[type] = CodeSplitterComponent

    name: str = "CodeSplitter"
    description: str = "Splits source code using language-aware separators."

    language: Language = Field(default=Language.PYTHON, description="Source code language preset.")
    parser: CodeParser = Field(default=CodeParser.REGEX, description="Parser to use for splitting.")
    keep_separator: bool = Field(default=True, description="Keep code-aware separators at chunk boundaries.")

    def _component_kwargs(self) -> dict[str, Any]:
        kwargs = super()._component_kwargs()
        kwargs.update(language=self.language, parser=self.parser)
        return kwargs
