"""Small HTML tree for extracting public Codeforces table rows and pre blocks."""
from dataclasses import dataclass, field
from html.parser import HTMLParser

VOID = frozenset("area base br col embed hr img input link meta param source track wbr".split())


@dataclass
class Node:
    tag: str
    attrs: dict = field(default_factory=dict)
    start: int = 0
    end: int = 0
    children: list = field(default_factory=list)

    def nodes(self, tag=None):
        stack = [self]
        while stack:
            node = stack.pop()
            if tag is None or node.tag == tag:
                yield node
            stack.extend(child for child in reversed(node.children) if isinstance(child, Node))

    def text(self):
        chunks, stack = [], list(reversed(self.children))
        while stack:
            item = stack.pop()
            if isinstance(item, Node):
                stack.extend(reversed(item.children))
            else:
                chunks.append(item)
        return "".join(chunks)


class Tree(HTMLParser):
    def __init__(self, markup):
        super().__init__(convert_charrefs=True)
        self.root = Node("")
        self.stack = [self.root]
        self.offsets = [0]
        self.offsets.extend(i+1 for i, c in enumerate(markup) if c == "\n")
        self.feed(markup)
        self.close()

    def absolute_offset(self):
        line, column = self.getpos()
        return self.offsets[line-1] + column

    def handle_starttag(self, tag, attrs):
        start = self.absolute_offset()
        node = Node(tag, dict(attrs), start, start+len(self.get_starttag_text()))
        self.stack[-1].children.append(node)
        if tag not in VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.stack.pop()

    def handle_endtag(self, tag):
        for i in range(len(self.stack)-1, 0, -1):
            if self.stack[i].tag == tag:
                self.stack[i].end = self.absolute_offset()+len(tag)+3
                del self.stack[i:]
                break

    def handle_data(self, data):
        self.stack[-1].children.append(data)
