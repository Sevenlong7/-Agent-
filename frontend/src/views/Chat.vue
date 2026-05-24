<template>
  <div class="chat-wrapper">
    <div class="chat-container">
      <!-- 标题区 -->
      <header class="chat-header">
        <h1 class="title">法律咨询智能助手</h1>
        <p class="disclaimer">AI 分析仅供参考，不构成正式法律意见</p>
      </header>

      <!-- 对话区 -->
      <main class="chat-body" ref="messagesContainer">
        <div v-if="messages.length === 0" class="empty-state">
          <div class="empty-icon">⚖️</div>
          <p class="empty-title">欢迎使用法律咨询智能助手</p>
          <p class="empty-hint">请输入您的法律问题，例如：</p>
          <div class="example-questions">
            <button
              v-for="q in examples"
              :key="q"
              class="example-chip"
              @click="inputText = q; sendMessage()"
            >{{ q }}</button>
          </div>
        </div>

        <div
          v-for="(msg, idx) in messages"
          :key="idx"
          :class="['message-row', msg.role]"
        >
          <div
            v-if="msg.content || !(loading && idx === messages.length - 1 && msg.role === 'assistant')"
            :class="['bubble', msg.role]"
          >
            <div class="bubble-text" v-html="msg.content"></div>
          </div>
        </div>

        <div v-if="loading && messages[messages.length - 1]?.content === ''" class="message-row assistant">
          <div class="bubble assistant loading-bubble">
            <div v-if="statusText" class="loading-status">{{ statusText }}</div>
            <div v-else class="typing-dots">
              <span></span><span></span><span></span>
            </div>
          </div>
        </div>
      </main>

      <!-- 输入区 -->
      <footer class="chat-footer">
        <div class="input-row">
          <n-input
            v-model:value="inputText"
            type="textarea"
            placeholder="请输入您的法律问题…"
            :autosize="{ minRows: 1, maxRows: 4 }"
            :disabled="loading"
            @keydown.enter.exact.prevent="sendMessage"
          />
          <n-button
            type="primary"
            :disabled="loading || !inputText.trim()"
            @click="sendMessage"
            class="send-btn"
          >
            发送
          </n-button>
        </div>
      </footer>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, nextTick, onMounted } from 'vue'
import { NInput, NButton } from 'naive-ui'

interface Message {
  role: 'user' | 'assistant'
  content: string
}

const messages = ref<Message[]>([])
const inputText = ref('')
const loading = ref(false)
const statusText = ref('')
const messagesContainer = ref<HTMLElement>()
const sessionId = ref<string>(crypto.randomUUID())

const statusLabels: Record<string, string> = {
  analyzing: '正在分析您的问题…',
  retrieving: '正在检索相关法条…',
  reranking: '正在筛选最匹配的法条…',
  generating: '正在生成法律建议…',
}

const examples = [
  '被公司无故辞退怎么维权？',
  '劳动合同到期不续签有补偿吗？',
  '工伤认定需要哪些材料？',
]

onMounted(() => {
  const stored = localStorage.getItem('legal_session_id')
  if (stored) {
    sessionId.value = stored
  } else {
    localStorage.setItem('legal_session_id', sessionId.value)
  }
})

function scrollToBottom() {
  nextTick(() => {
    if (messagesContainer.value) {
      messagesContainer.value.scrollTop = messagesContainer.value.scrollHeight
    }
  })
}

async function sendMessage() {
  const text = inputText.value.trim()
  if (!text || loading.value) return

  messages.value.push({ role: 'user', content: text })
  inputText.value = ''
  loading.value = true
  scrollToBottom()

  messages.value.push({ role: 'assistant', content: '' })

  try {
    const response = await fetch('/api/v1/chat/send', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message: text,
        session_id: sessionId.value,
      }),
    })

    const reader = response.body?.getReader()
    const decoder = new TextDecoder()
    if (!reader) return

    let buffer = ''
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() || ''
      for (const line of lines) {
        if (line.startsWith('data: ')) {
          try {
            const data = JSON.parse(line.slice(6))
            if (data.status) {
              statusText.value = statusLabels[data.status] || data.status
            }
            if (data.token) {
              // 收到第一个 token 时清除状态文字
              if (statusText.value) statusText.value = ''
              const lastMsg = messages.value[messages.value.length - 1]
              if (lastMsg) lastMsg.content += data.token
            }
          } catch { /* skip invalid JSON lines */ }
        }
      }
      scrollToBottom()
    }
  } catch {
    const lastMsg = messages.value[messages.value.length - 1]
    if (lastMsg) lastMsg.content = '抱歉，服务暂时不可用，请稍后重试。'
  } finally {
    loading.value = false
    statusText.value = ''
    scrollToBottom()
  }
}
</script>

<style scoped>
/* ========== 整体布局 ========== */
.chat-wrapper {
  width: 100%;
  height: 100vh;
  display: flex;
  justify-content: center;
  background: #f0f2f5;
}

.chat-container {
  width: 100%;
  max-width: 920px;
  height: 100vh;
  display: flex;
  flex-direction: column;
  background: #fff;
  box-shadow: 0 0 40px rgba(0, 0, 0, 0.04);
}

/* ========== 标题区 ========== */
.chat-header {
  flex-shrink: 0;
  padding: 32px 40px 20px;
  text-align: center;
  border-bottom: 1px solid #f0f0f0;
}

.title {
  margin: 0;
  font-size: 24px;
  font-weight: 700;
  color: #1a1a2e;
  letter-spacing: 2px;
}

.disclaimer {
  margin: 8px 0 0;
  font-size: 12.5px;
  color: #bfbfbf;
  font-weight: 400;
}

/* ========== 对话区 ========== */
.chat-body {
  flex: 1;
  overflow-y: auto;
  padding: 28px 40px;
  background: #fafbfc;
  scroll-behavior: smooth;
}

/* 自定义滚动条 */
.chat-body::-webkit-scrollbar {
  width: 5px;
}
.chat-body::-webkit-scrollbar-track {
  background: transparent;
}
.chat-body::-webkit-scrollbar-thumb {
  background: #d9d9d9;
  border-radius: 10px;
}
.chat-body::-webkit-scrollbar-thumb:hover {
  background: #bfbfbf;
}

/* ========== 空状态 ========== */
.empty-state {
  text-align: center;
  padding-top: 60px;
}
.empty-icon {
  font-size: 48px;
  margin-bottom: 16px;
}
.empty-title {
  font-size: 18px;
  font-weight: 600;
  color: #333;
  margin: 0 0 8px;
}
.empty-hint {
  font-size: 14px;
  color: #999;
  margin: 0 0 20px;
}
.example-questions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  justify-content: center;
}
.example-chip {
  padding: 8px 20px;
  font-size: 13.5px;
  color: #1677ff;
  background: #f0f5ff;
  border: 1px solid #d6e4ff;
  border-radius: 20px;
  cursor: pointer;
  transition: all 0.2s;
}
.example-chip:hover {
  background: #e6f0ff;
  border-color: #91caff;
  color: #0958d9;
}

/* ========== 消息行 ========== */
.message-row {
  display: flex;
  margin-bottom: 24px;
}
.message-row.user {
  justify-content: flex-end;
}
.message-row.assistant {
  justify-content: flex-start;
}

/* ========== 气泡 ========== */
.bubble {
  max-width: 76%;
  padding: 14px 22px;
  font-size: 15px;
  line-height: 1.7;
  word-break: break-word;
}

.bubble.user {
  background: #1677ff;
  color: #fff;
  border-radius: 20px 20px 6px 20px;
  box-shadow: 0 3px 12px rgba(22, 119, 255, 0.22);
}

.bubble.assistant {
  background: #fff;
  color: #2c2c2c;
  border-radius: 20px 20px 20px 6px;
  box-shadow: 0 1px 6px rgba(0, 0, 0, 0.06);
  border: 1px solid #f0f0f0;
}

.bubble-text :deep(p) {
  margin: 8px 0;
}
.bubble-text :deep(p:first-child) {
  margin-top: 0;
}
.bubble-text :deep(p:last-child) {
  margin-bottom: 0;
}

/* ========== 加载动画 ========== */
.loading-bubble {
  padding: 18px 28px;
}

.loading-status {
  font-size: 14px;
  color: #888;
  display: flex;
  align-items: center;
  gap: 8px;
}

.loading-status::before {
  content: '';
  width: 14px;
  height: 14px;
  border: 2px solid #d9d9d9;
  border-top-color: #1677ff;
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}

@keyframes spin {
  to { transform: rotate(360deg); }
}

.typing-dots {
  display: flex;
  gap: 6px;
  align-items: center;
}

.typing-dots span {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: #bfbfbf;
  animation: dotPulse 1.4s infinite ease-in-out both;
}

.typing-dots span:nth-child(1) { animation-delay: 0s; }
.typing-dots span:nth-child(2) { animation-delay: 0.2s; }
.typing-dots span:nth-child(3) { animation-delay: 0.4s; }

@keyframes dotPulse {
  0%, 80%, 100% {
    transform: scale(0.5);
    opacity: 0.3;
  }
  40% {
    transform: scale(1);
    opacity: 1;
  }
}

/* ========== 输入区 ========== */
.chat-footer {
  flex-shrink: 0;
  padding: 16px 40px 22px;
  background: #fff;
  border-top: 1px solid #f0f0f0;
  box-shadow: 0 -2px 12px rgba(0, 0, 0, 0.03);
}

.input-row {
  display: flex;
  gap: 12px;
  align-items: flex-end;
}

.input-row :deep(.n-input) {
  flex: 1;
}

/* 胶囊输入框 */
.input-row :deep(.n-input .n-input__wrapper) {
  border-radius: 26px !important;
  background: #f5f6f8;
  border: 1.5px solid transparent;
  transition: all 0.25s ease;
  padding: 6px 20px;
}
.input-row :deep(.n-input .n-input__wrapper:hover) {
  background: #f0f1f3;
}
.input-row :deep(.n-input .n-input__wrapper.n-input__wrapper--focus) {
  background: #fff;
  border-color: #1677ff;
  box-shadow: 0 0 0 4px rgba(22, 119, 255, 0.08);
}
.input-row :deep(.n-input .n-input__border),
.input-row :deep(.n-input .n-input__state-border) {
  border: none !important;
}
.input-row :deep(.n-input textarea) {
  font-size: 14.5px;
  line-height: 1.55;
  padding: 4px 0;
  resize: none;
  background: transparent;
  color: #333;
}
.input-row :deep(.n-input textarea::placeholder) {
  color: #bfbfbf;
}

/* 发送按钮 */
.send-btn {
  border-radius: 24px !important;
  padding: 0 22px !important;
  height: 42px !important;
  font-size: 15px !important;
  font-weight: 600 !important;
  flex-shrink: 0;
  transition: all 0.2s ease;
  background: #1677ff !important;
  border-color: #1677ff !important;
}

.send-btn:not(.n-button--disabled):hover {
  background: #4096ff !important;
  border-color: #4096ff !important;
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(22, 119, 255, 0.3);
}

.send-btn:not(.n-button--disabled):active {
  background: #0958d9 !important;
  border-color: #0958d9 !important;
  transform: translateY(0);
}

.send-btn.n-button--disabled {
  background: #f0f0f0 !important;
  border-color: #f0f0f0 !important;
  color: #bfbfbf !important;
}
</style>
