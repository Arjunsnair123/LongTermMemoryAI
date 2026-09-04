const chatBox = document.getElementById("chat-box");
const userInput = document.getElementById("user-input");
const sendButton = document.getElementById("send-button");


// FastAPI backend URL
const API_URL = "http://localhost:8000/chat";


// Add a message to the chat
function addMessage(text, sender) {

    const message = document.createElement("div");

    message.classList.add("message");

    if (sender === "user") {
        message.classList.add("user-message");
    } else {
        message.classList.add("bot-message");
    }

    message.textContent = text;

    chatBox.appendChild(message);

    // Scroll to latest message
    chatBox.scrollTop = chatBox.scrollHeight;

    return message;
}


// Send message to FastAPI
async function sendMessage() {

    const message = userInput.value.trim();

    if (message === "") {
        return;
    }

    // Display user's message
    addMessage(message, "user");

    // Clear input
    userInput.value = "";

    // Disable input while waiting
    userInput.disabled = true;
    sendButton.disabled = true;

    // Show loading message
    const thinkingMessage = addMessage("Thinking...", "bot");

    try {

        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                message: message
            })

        });


        // Check whether request was successful
        if (!response.ok) {
            throw new Error("Server returned an error");
        }


        const data = await response.json();


        // Replace "Thinking..." with AI response
        thinkingMessage.textContent = data.response;


    } catch (error) {

        console.error("Error:", error);

        thinkingMessage.textContent =
            "Unable to connect to the AI server.";

    }


    // Enable input again
    userInput.disabled = false;
    sendButton.disabled = false;

    userInput.focus();
}


// Send button
sendButton.addEventListener("click", sendMessage);


// Press Enter to send
userInput.addEventListener("keydown", function(event) {

    if (event.key === "Enter") {
        sendMessage();
    }

});