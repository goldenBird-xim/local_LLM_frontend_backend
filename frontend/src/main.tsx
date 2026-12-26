import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

type Document = {
  id: string;
  filename: string;
  pages: number;
  chunks: number;
  created_at: string;
};
type Source = {
  number: number;
  document_id: string;
  filename: string;
  page: number;
  excerpt: string;
};
type Message = {
  id?: string;
  role: "user" | "assistant";
  content: string;
  sources: Source[];
};
type Conversation = { id: string; title: string; created_at: string };

async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${response.status})`);
  }
  return response.json();
}

function App() {
  const [documents, setDocuments] = useState<Document[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [documentId, setDocumentId] = useState("");
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [configured, setConfigured] = useState(true);
  const fileRef = useRef<HTMLInputElement>(null);
  // Reference to the end of the messages list for auto-scrolling, ref is initialized to null
  const endRef = useRef<HTMLDivElement>(null);

  const refresh = async () => {
    const [docs, chats, health] = await Promise.all([
      api<Document[]>("/documents"),
      api<Conversation[]>("/conversations"),
      api<{ configured: boolean }>("/health"),
    ]);
    setDocuments(docs);
    setConversations(chats);
    setConfigured(health.configured);
  };
  useEffect(() => {
    refresh().catch((e) => setError(e.message));
  }, []);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  const upload = async (file: File) => {
    setError("");
    setBusy(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const doc = await api<Document>("/documents", {
        method: "POST",
        body: form,
      });
      await refresh();
      setDocumentId(doc.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  };

  const openConversation = async (id: string) => {
    setError("");
    try {
      const chat = await api<{ messages: Message[] }>(`/conversations/${id}`);
      setConversationId(id);
      setMessages(chat.messages);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const ask = async (event: React.FormEvent) => {
    event.preventDefault();
    const text = question.trim();
    if (!text || busy) return;
    setQuestion("");
    setError("");
    setBusy(true);
    setMessages((items) => [
      ...items,
      { role: "user", content: text, sources: [] },
    ]);
    try {
      const result = await api<{
        conversation_id: string;
        answer: string;
        sources: Source[];
      }>("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: text,
          conversation_id: conversationId,
          document_id: documentId || null,
        }),
      });
      setConversationId(result.conversation_id);
      setMessages((items) => [
        ...items,
        { role: "assistant", content: result.answer, sources: result.sources },
      ]);
      setConversations(await api<Conversation[]>("/conversations"));
    } catch (e) {
      setError((e as Error).message);
      setMessages((items) => items.slice(0, -1));
      setQuestion(text);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-icon">▤</span>
          <span>
            Document Chat<small>Your research workspace</small>
          </span>
        </div>
        <button
          className="new-chat"
          onClick={() => {
            setConversationId(null);
            setMessages([]);
            setError("");
          }}
        >
          ＋ New conversation
        </button>
        <section className="side-section">
          <h2>
            DOCUMENTS <span>{documents.length}</span>
          </h2>
          <input
            ref={fileRef}
            type="file"
            accept=".pdf,application/pdf"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) upload(file);
            }}
          />
          <button
            className="upload"
            disabled={busy}
            onClick={() => fileRef.current?.click()}
          >
            ↑ Upload PDF
          </button>
          <div className="document-list">
            {documents.map((doc) => (
              <button
                key={doc.id}
                className={`document ${documentId === doc.id ? "selected" : ""}`}
                onClick={() =>
                  setDocumentId(documentId === doc.id ? "" : doc.id)
                }
                title={doc.filename}
              >
                <span>▤</span>
                <span className="truncate">
                  {doc.filename}
                  <small>
                    {doc.pages} pages · {doc.chunks} sections
                  </small>
                </span>
              </button>
            ))}
          </div>
        </section>
        <section className="side-section chats">
          <h2>RECENT CONVERSATIONS</h2>
          {conversations.map((chat) => (
            <button
              key={chat.id}
              className={`chat-link ${conversationId === chat.id ? "selected" : ""}`}
              onClick={() => openConversation(chat.id)}
            >
              ◇ <span className="truncate">{chat.title}</span>
            </button>
          ))}
        </section>
        <div className="sidebar-footer">
          Built with OpenAI · LangChain · Chroma
        </div>
      </aside>
      <main className="main">
        <header>
          <div>
            <strong>
              {conversationId
                ? conversations.find((c) => c.id === conversationId)?.title ||
                  "Conversation"
                : "New conversation"}
            </strong>
            <span>
              {documentId
                ? documents.find((d) => d.id === documentId)?.filename
                : "Searching all documents"}
            </span>
          </div>
          <span className="status">● Local workspace</span>
        </header>
        <div className="content">
          {!configured && (
            <div className="notice">
              Local models are not ready. Install and start Ollama, then run
              <code> ollama pull gemma3:270m</code> and
              <code> ollama pull all-minilm</code>.
            </div>
          )}
          {error && (
            <div className="error" role="alert">
              {error}
            </div>
          )}
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="hero-icon">▤</div>
              <h1>Ask your documents anything.</h1>
              <p>
                Upload a PDF, ask a question, and get an answer with the
                sections that support it.
              </p>
              <div className="steps">
                <div>
                  <b>01</b>
                  <strong>Upload</strong>
                  <span>Add a text based PDF</span>
                </div>
                <div>
                  <b>02</b>
                  <strong>Ask</strong>
                  <span>Search one or all documents</span>
                </div>
                <div>
                  <b>03</b>
                  <strong>Verify</strong>
                  <span>Review sources by page</span>
                </div>
              </div>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message, index) => (
                <article
                  className={`message ${message.role}`}
                  key={message.id || index}
                >
                  <div className="avatar">
                    {message.role === "user" ? "Y" : "▤"}
                  </div>
                  <div className="message-body">
                    <div className="speaker">
                      {message.role === "user" ? "You" : "Document Chat"}
                    </div>
                    <div className="message-text">{message.content}</div>
                    {message.sources.length > 0 && (
                      <div className="sources">
                        <h3>Sources</h3>
                        {message.sources.map((source) => (
                          <details key={source.number}>
                            <summary>
                              [{source.number}] {source.filename} · Page{" "}
                              {source.page}
                            </summary>
                            <p>{source.excerpt}</p>
                          </details>
                        ))}
                      </div>
                    )}
                  </div>
                </article>
              ))}
              {busy && (
                <div className="thinking">
                  Finding relevant sections and writing an answer…
                </div>
              )}
              // Reference element for auto-scrolling to the end of the messages list
              <div ref={endRef} />
            </div>
          )}
        </div>
        <form className="composer" onSubmit={ask}>
          <div className="composer-inner">
            <select
              aria-label="Document to search"
              value={documentId}
              onChange={(e) => setDocumentId(e.target.value)}
            >
              <option value="">All documents</option>
              {documents.map((doc) => (
                <option key={doc.id} value={doc.id}>
                  {doc.filename}
                </option>
              ))}
            </select>
            <div className="input-row">
              <textarea
                aria-label="Question"
                placeholder="Ask a question about your documents…"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    e.currentTarget.form?.requestSubmit();
                  }
                }}
                rows={2}
              />
              <button
                type="submit"
                disabled={busy || !question.trim() || documents.length === 0}
                aria-label="Send question"
              >
                ➤
              </button>
            </div>
          </div>
          <p>
            Answers are generated from retrieved PDF sections. Check the cited
            excerpts for accuracy.
          </p>
        </form>
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
