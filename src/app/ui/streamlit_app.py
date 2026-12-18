"""Streamlit chat interface for the mediasoup assistant.

Only UI code lives here; the agent and search come from ``app.mediasoup_agent``
and conversations are persisted by ``app.data.conversation_store``.
Run it from the project root with ``uv run app``.
"""

from collections.abc import AsyncIterator
from pathlib import Path

import streamlit as st
from pydantic_ai.messages import ModelMessage

from app.data.conversation_store import Conversation, ConversationStore
from app.data.search_tools import RepositorySearch
from app.data.source_code import SourceCode
from app.mediasoup_agent import (
    REPO_BRANCH,
    REPO_NAME,
    REPO_OWNER,
    MediasoupAgent,
    load_mediasoup_search,
    load_mediasoup_source_code,
    refresh_mediasoup_docs,
)

CONVERSATIONS_DIR = Path("conversations")
CHAT_PARAM = "chat"  # URL query parameter holding the open conversation's id

@st.cache_resource(show_spinner="Loading and indexing the mediasoup documentation...")
def get_search() -> RepositorySearch:
    """Build the search index once per server process and share it between sessions."""
    search = load_mediasoup_search()
    # Load the model and the (cached) embeddings now, not on the first question.
    # (assigned so Streamlit's "magic" doesn't render the bare expressions)
    _ = search.embedding_model
    _ = search.vector_index
    return search


@st.cache_resource(show_spinner="Indexing the mediasoup source code...")
def get_source_code() -> SourceCode:
    """Like ``get_search``, for the source code the agent searches when the docs aren't enough."""
    source_code = load_mediasoup_source_code()
    _ = source_code.index.vector_index  # index now, not in the middle of the first answer that needs it
    return source_code


def refresh_docs() -> None:
    """Download the docs and code again and rebuild the shared search indexes for all sessions."""
    try:
        with st.spinner("Downloading the latest mediasoup documentation..."):
            refresh_mediasoup_docs()
    except Exception as error:  # keep the cached docs and the running index
        st.error(f"Could not refresh the documentation: {error}")
        return
    get_search.clear()
    get_source_code.clear()
    st.toast("Documentation refreshed.", icon="🔄")


@st.cache_resource
def get_store() -> ConversationStore:
    return ConversationStore(CONVERSATIONS_DIR)


def current_conversation() -> Conversation:
    """The conversation named in the URL, or a new, not yet saved one."""
    conversation_id = st.query_params.get(CHAT_PARAM)
    if conversation_id:
        conversation = get_store().load(conversation_id)
        if conversation is not None:
            return conversation
        st.query_params.pop(CHAT_PARAM, None)  # unknown or deleted id
    return Conversation()


def open_conversation(conversation_id: str | None) -> None:
    if conversation_id is None:
        st.query_params.pop(CHAT_PARAM, None)
    else:
        st.query_params[CHAT_PARAM] = conversation_id
    st.rerun()


def stream_answer(
    question: str,
    history: list[ModelMessage],
    on_finish,
) -> AsyncIterator[str]:
    # A fresh agent per question: its async client then belongs to the event loop
    # Streamlit runs this stream on. The expensive search index is shared.
    agent = MediasoupAgent(get_search(), source_code=get_source_code())
    return agent.ask_stream(question, message_history=history, on_finish=on_finish)


def render_sidebar(conversation: Conversation) -> None:
    with st.sidebar:
        st.title("📡 mediasoup assistant")
        st.markdown(
            "Answers questions about the "
            f"[{REPO_OWNER}/{REPO_NAME}](https://github.com/{REPO_OWNER}/{REPO_NAME}/tree/{REPO_BRANCH}) "
            "documentation, with links to the sources it used."
        )

        if st.button("New chat", icon="✏️", type="primary", width="stretch"):
            open_conversation(None)

        st.subheader("History")
        saved = get_store().list()
        if not saved:
            st.caption("Your conversations will appear here.")
        for item in saved:
            is_open = item.id == conversation.id
            if st.button(
                item.title,
                key=f"chat-{item.id}",
                type="secondary" if is_open else "tertiary",
                width="stretch",
                help=item.updated_at.astimezone().strftime("Last message: %d %b %Y, %H:%M"),
            ):
                open_conversation(item.id)

        if conversation.messages:
            st.divider()
            if st.button("Delete this chat", icon="🗑️", width="stretch"):
                get_store().delete(conversation.id)
                open_conversation(None)

        st.divider()
        if st.button(
            "Refresh docs",
            icon="🔄",
            width="stretch",
            help="Download the latest documentation instead of using the cached copy.",
        ):
            refresh_docs()


def render_welcome():
    """Intro for an empty chat; returns an example question if one was clicked."""
    st.markdown("### How can I help with mediasoup?")
    st.caption("Ask anything about the library, its build, tests or changelog.")

def render_messages(conversation: Conversation) -> None:
    for message in conversation.messages:
        with st.chat_message(message.role):
            st.markdown(message.content)


def handle_question(conversation: Conversation, question: str) -> None:
    with st.chat_message("user"):
        st.markdown(question)

    finished_history: list[ModelMessage] = []
    with st.chat_message("assistant"):
        try:
            # The spinner covers the pauses while the agent searches; the text
            # appears token by token as soon as the model starts writing.
            with st.spinner("Searching the documentation..."):
                answer = st.write_stream(
                    stream_answer(question, conversation.agent_history, finished_history.extend),
                    cursor="▌",
                )
        except Exception as error:  # show the failure in the chat instead of crashing the page
            st.error(f"Sorry, something went wrong: {error}")
            return

    # Only save complete turns, so the shown chat and the agent's memory stay in sync.
    conversation.add_exchange(question, answer, finished_history)
    get_store().save(conversation)
    open_conversation(conversation.id)  # put it in the URL and refresh the sidebar


def main() -> None:
    st.set_page_config(page_title="mediasoup assistant", page_icon="📡", layout="centered")

    conversation = current_conversation()
    render_sidebar(conversation)
    get_search()
    get_source_code()

    example = None
    if conversation.messages:
        render_messages(conversation)
    else:
        render_welcome()

    question = st.chat_input("Ask a question about mediasoup...")
    if question:
        handle_question(conversation, question)


main()
