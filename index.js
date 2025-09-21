import { ChatPromptTemplate } from "@langchain/core/prompts";
import { vectorStore } from "./rag.js";
import {
  RunnablePassthrough,
  RunnableSequence,
} from "@langchain/core/runnables";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { ChatOpenAI } from "@langchain/openai";
import "dotenv/config";

const vectorStoreRetriever = vectorStore.asRetriever();
const SYSTEM_TEMPLATE = `Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
----------------
{context}`;

const prompt = ChatPromptTemplate.fromMessages([
  ["system", SYSTEM_TEMPLATE],
  ["human", "{question}"],
]);
const model = new ChatOpenAI({
  model: "deepseek/deepseek-chat-v3.1:free",
  temperature: 0,
  apiKey: process.env.FREE_API,
  configuration: {
    baseURL: "https://openrouter.ai/api/v1",
  },
});

const chain = RunnableSequence.from([
  {
    context: vectorStoreRetriever,
    question: new RunnablePassthrough(),
  },
  prompt,
  model,
  new StringOutputParser(),
]);

const answer = await chain.invoke("Tall me about 'Count down slowly?' ");

console.log({ answer });
