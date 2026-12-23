from techstack.text import html_to_text


def test_html_to_text_handles_blocks_and_lists():
    html = "<p>Hello <b>world</b></p><ul><li>Python</li><li>SQL &amp; RAG</li></ul>"
    assert html_to_text(html) == "Hello world\n- Python\n- SQL & RAG"


def test_html_to_text_skips_scripts_and_normalizes_whitespace():
    html = (
        "<style>.x{color:red}</style><script>alert('x')</script>"
        "<div>  First&nbsp;&nbsp;line  </div>\n\n<div>Second\tline</div>"
    )
    assert html_to_text(html) == "First line\nSecond line"


def test_html_to_text_handles_br_and_empty_input():
    assert html_to_text("One<br>Two<br/>Three") == "One\nTwo\nThree"
    assert html_to_text("") == ""
