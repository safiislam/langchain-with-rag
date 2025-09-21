import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { Pinecone as PineconeClient } from "@pinecone-database/pinecone";
import "dotenv/config";
import { PineconeStore } from "@langchain/pinecone";

const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "text-embedding-004",
});
const pinecone = new PineconeClient();
const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX);

export const vectorStore = await PineconeStore.fromExistingIndex(embeddings, {
  pineconeIndex,
  maxConcurrency: 5,
});

export async function rag(path) {
  const loader = new PDFLoader(path, { splitPages: false });
  const docs = await loader.load();
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 100,
  });
  const splitText = await splitter.splitText(docs[0].pageContent);
  const documents = splitText.map((chunk) => {
    return {
      pageContent: chunk,
      metadata: docs[0].metadata,
    };
  });
  await vectorStore.addDocuments(documents);
}

rag("./101_HealthTips.pdf");
